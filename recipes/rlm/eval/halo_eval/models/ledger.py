"""Persistent completion cache and shared, pre-dispatch spend reservation (SQLite).

Every model call is reserved against --max-cost-usd before it is sent, and every
response is cached so a rerun replays saved calls instead of paying again.
"""

import gzip
import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .errors import (
    EMPTY_RESPONSE_502,
    LEGACY_EMPTY_RESPONSE_502,
    LEGACY_TLS_CONNECT_TIMEOUT,
    MISSING_USAGE,
    BudgetStop,
    PendingReceipt,
    ProviderError,
)


def valid_charge(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def packed(value):
    return gzip.compress(encode(value), compresslevel=2)


def unpacked(value):
    return json.loads(gzip.decompress(value))


class Ledger:
    def __init__(self, db, limit):
        self.db = Path(db)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Set a finite, positive shared limit.")
        with closing(self.connect()) as c:
            c.execute("pragma journal_mode=wal")
            c.executescript("""
              create table if not exists settings(name text primary key, value text not null);
              create table if not exists calls(
                key text primary key, model text not null, provider text not null, role text not null,
                state text not null, reserve real not null, usd real, started real not null, ended real,
                request blob not null, answer blob, error text);
              create table if not exists results(
                arm text not null, id text not null, suite text not null, signature text not null,
                raw text, trace blob, calls blob, elapsed real, error text,
                primary key(arm,id));
              create index if not exists calls_spend on calls(state,usd,reserve);
              create table if not exists retry_heads(request_key text primary key, attempt integer not null);
              create table if not exists generation_receipts(call_key text primary key, raw blob not null);
              create table if not exists legacy_replacements(call_key text primary key);
            """)
            c.execute("insert or ignore into settings values ('cap',?)", (str(limit),))
            saved = float(
                c.execute("select value from settings where name='cap'").fetchone()[0]
            )
            if abs(saved - limit) > 1e-9:
                raise ValueError(f"Shared ledger already has a limit of {saved}.")
            # This exact libcurl message reports a timeout during TLS setup, before the
            # HTTP request body can be transmitted. Keep all other curl 28 holds.
            c.execute(
                "update calls set state='rejected' where state='unknown' and usd is null "
                "and answer is null and error in (?,?)",
                (LEGACY_TLS_CONNECT_TIMEOUT, LEGACY_TLS_CONNECT_TIMEOUT + "\n"),
            )
            c.execute(
                "update calls set state='rejected' where state='unknown' and usd is null "
                "and answer is null and error=? and provider in ('google-ai-studio/flex','Google AI Studio')",
                (LEGACY_EMPTY_RESPONSE_502,),
            )
            # Only a new invocation may retry a previously confirmed, unbilled failure.
            # Use the existing error messages so ledgers from older runs can resume.
            self.retryable_at_start = {
                row[0]
                for row in c.execute(
                    """
                    select key from calls where state='rejected' and usd is null and (
                        error glob 'OpenRouter 429:*' or error in (?,?,?,?,
                            'curl connection failed before dispatch (6).',
                            'curl connection failed before dispatch (7).',
                            'curl TLS handshake timed out before dispatch.',
                            'Gemini Flex retry deadline reached before dispatch.'
                        ))
                """,
                    (
                        LEGACY_TLS_CONNECT_TIMEOUT,
                        LEGACY_TLS_CONNECT_TIMEOUT + "\n",
                        LEGACY_EMPTY_RESPONSE_502,
                        EMPTY_RESPONSE_502,
                    ),
                )
            }

    def record_setting(self, name, value):
        with closing(self.connect()) as c:
            c.execute("insert or ignore into settings values (?,?)", (name, value))
            saved = c.execute(
                "select value from settings where name=?", (name,)
            ).fetchone()[0]
            if saved != value:
                raise ValueError(
                    "Saved run configuration differs for "
                    + name
                    + ". Use a new output directory."
                )

    def connect(self):
        c = sqlite3.connect(self.db, timeout=90, isolation_level=None)
        c.execute("pragma busy_timeout=90000")
        return c

    def allow_one_legacy_replacement(self, key):
        """Authorize one new attempt only for a legacy missing-usage response lost before receipt capture."""
        with closing(self.connect()) as c:
            c.execute("begin immediate")
            eligible = c.execute(
                "select 1 from calls c where key=? and state='unknown' and error=? and answer is null "
                "and usd is null and not exists (select 1 from generation_receipts where call_key=c.key)",
                (key, MISSING_USAGE),
            ).fetchone()
            if not eligible:
                raise ValueError(
                    "This attempt has no unrecoverable legacy usage record."
                )
            c.execute("insert or ignore into legacy_replacements values (?)", (key,))
            c.commit()

    def save_receipt(self, key, response, error):
        """Preserve the raw completion and its reservation before any metadata lookup."""
        with closing(self.connect()) as c:
            c.execute("begin immediate")
            c.execute(
                "insert or ignore into generation_receipts values(?,?)",
                (key, packed(response)),
            )
            c.execute(
                "update calls set state='unknown', ended=?, error=? where key=? and state='active'",
                (time.time(), error, key),
            )
            c.commit()

    def reserve(self, request_key, payload, role, reserve):
        with closing(self.connect()) as c:
            while True:
                c.execute("begin immediate")
                head = c.execute(
                    "select attempt from retry_heads where request_key=?",
                    (request_key,),
                ).fetchone()
                attempt = head[0] if head else 0
                key = f"{request_key}:retry:{attempt}" if attempt else request_key
                row = c.execute(
                    "select state,answer,error,started from calls where key=?", (key,)
                ).fetchone()
                retry = row and row[0] == "rejected" and key in self.retryable_at_start
                if row and row[0] == "unknown":
                    receipt = c.execute(
                        "select raw from generation_receipts where call_key=?", (key,)
                    ).fetchone()
                    if receipt:
                        c.commit()
                        raise PendingReceipt(key, unpacked(receipt[0]))
                    retry = bool(
                        c.execute(
                            "select 1 from legacy_replacements where call_key=?", (key,)
                        ).fetchone()
                    )
                if row and not retry:
                    c.commit()
                    if row[0] == "done":
                        return key, unpacked(row[1])
                    if row[0] != "active":
                        raise ProviderError(row[2] or row[0])
                    if time.time() - row[3] > 700:
                        raise ProviderError(
                            "Unresolved prior dispatch. Inspect its reservation."
                        )
                    time.sleep(0.3)
                    continue
                used = c.execute(
                    "select coalesce(sum(case when state='done' then usd when state in ('active','unknown') then reserve else 0 end),0) from calls"
                ).fetchone()[0]
                if used + reserve > self.limit:
                    c.rollback()
                    raise BudgetStop(
                        f"Shared credit limit: spent/reserved ${used:.4f}, next call up to ${reserve:.4f}."
                    )
                if retry:
                    # Preserve the original attempt, its billing state and all result references.
                    # Publish the replacement reservation in the same write transaction.
                    attempt += 1
                    key = f"{request_key}:retry:{attempt}"
                    c.execute(
                        "insert or replace into retry_heads(request_key,attempt) values (?,?)",
                        (request_key, attempt),
                    )
                c.execute(
                    "insert into calls(key,model,provider,role,state,reserve,started,request) values(?,?,?,?,'active',?,?,?)",
                    (
                        key,
                        payload["model"],
                        # OpenRouter names the provider in the payload; direct APIs are their own.
                        (payload.get("provider") or {}).get("only", ["OpenAI"])[0],
                        role,
                        reserve,
                        time.time(),
                        packed(payload),
                    ),
                )
                c.commit()
                return key, None

    def finish(self, key, state, answer=None, usd=None, error=None):
        with closing(self.connect()) as c:
            c.execute(
                "update calls set state=?, ended=?,answer=?,usd=?,error=? where key=? "
                "and (state!='done' or ?=0)",
                (
                    state,
                    time.time(),
                    packed(answer) if answer is not None else None,
                    usd,
                    error,
                    key,
                    int(
                        bool(
                            answer
                            and answer.get("usage", {}).get("cost_source")
                            == "openrouter_zero_completion_insurance"
                        )
                    ),
                ),
            )

    def result(self, arm, item, sig, raw, trace, calls, elapsed, error):
        with closing(self.connect()) as c:
            c.execute(
                "insert or replace into results values(?,?,?,?,?,?,?,?,?)",
                (
                    arm,
                    item["id"],
                    item["suite"],
                    sig,
                    raw,
                    packed(trace),
                    packed(calls),
                    elapsed,
                    error,
                ),
            )
