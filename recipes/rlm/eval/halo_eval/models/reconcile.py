"""Get saved generation charges from OpenRouter without calling a model."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .errors import ProviderError
from .ledger import Ledger, unpacked
from .router import Router, key_from_file


def reconcile(db_path, api_key, allow_replacement=None):
    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as c:
        cap = float(
            c.execute("select value from settings where name='cap'").fetchone()[0]
        )
    ledger = Ledger(db_path, cap)
    if allow_replacement:
        ledger.allow_one_legacy_replacement(allow_replacement)
    with closing(ledger.connect()) as c:
        records = c.execute(
            "select c.key,c.model,c.provider,c.role,r.raw,c.state,c.answer "
            "from generation_receipts r join calls c on c.key=r.call_key"
        ).fetchall()
        # Recheck policy-derived zero charges in case generation metadata became available.
        pending = [
            row[:5]
            for row in records
            if row[5] == "unknown"
            or (
                row[5] == "done"
                and row[6]
                and unpacked(row[6]).get("usage", {}).get("cost_source")
                == "openrouter_zero_completion_insurance"
            )
        ]
    failed = []
    for key, model, provider, role, blob in pending:
        raw = unpacked(blob)
        if provider == "google-ai-studio/flex":
            provider, tier = "Google AI Studio", "flex"
        else:
            tier = None
        router = Router(
            ledger, api_key, model, provider, (), None, None, None, service_tier=tier
        )
        try:
            router.resolve_receipt(key, raw, role)
        except ProviderError as exc:
            failed.append({"key": key, "reason": str(exc)})
    with closing(ledger.connect()) as c:
        unknown = c.execute(
            "select count(*),coalesce(sum(reserve),0) from calls where state='unknown'"
        ).fetchone()
    return {
        "receipt_lookups": len(pending),
        "errors": failed,
        "unknown_attempts": unknown[0],
        "unknown_reserved_usd": unknown[1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument(
        "--allow-one-legacy-replacement",
        metavar="CALL_KEY",
        help="Permit one separately reserved attempt for a legacy response with lost usage and no saved receipt.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            reconcile(
                args.output / "ledger.sqlite",
                key_from_file(args.env_file),
                args.allow_one_legacy_replacement,
            ),
            indent=2,
        )
    )
