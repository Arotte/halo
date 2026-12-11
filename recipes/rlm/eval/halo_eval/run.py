"""Run one reproducible model and method on the frozen matched test. See docs/RUNNER.md.

    python -m halo_eval.run --model mini --method rlm --output ../runs/NAME --max-cost-usd 0.10 ...
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
import hashlib
from pathlib import Path
import time

from .agent import GEMINI_CONSOLE
from .chat import direct_messages
from .datasets import load_items
from .datasets.external import direct_response
from .methods import METHODS, run_method
from .models.errors import BudgetStop, ProviderError
from .models.ledger import Ledger, encode
from .models.router import OpenAIRouter, Router, key_from_file
from .models.tokenizer import MiniTokens
from .paths import EVAL_ROOT

DOCUMENT_METHODS = {
    "core",
    "oolong_trec_coarse",
    "oolong_pairs",
    "s_niah",
    "cuad",
    "contractnli",
}
MODELS = {
    "mini": (
        "thinkingmachines/inkling-2-mini",
        "DeepInfra",
        (0.075, 0.30),
        "low",
        None,
    ),
    "frontier": (
        "google/gemini-2.5-flash-lite",
        "Google AI Studio",
        (0.05, 0.20),
        None,
        "flex",
    ),
    # OpenAI direct. Prices: standard input, output per million tokens; the router
    # also needs the cached-input price (OPENAI_PRICES).
    "luna": ("gpt-6-luna", "OpenAI", (0.20, 1.00), "low", "flex"),
}
OPENAI_PRICES = {"gpt-6-luna": (0.20, 0.02, 1.00)}


def execute(args):
    profile = MODELS[args.model]
    if args.effort:
        profile = profile[:3] + (args.effort,) + profile[4:]
    limits = {
        k: v
        for k, v in (
            ("max_tokens", args.answer_tokens),
            ("root_tokens", args.root_tokens),
            ("map_tokens", args.map_tokens),
            ("reader_tokens", args.reader_tokens),
            ("window", args.window),
        )
        if v is not None
    }
    arm = f"{args.model}-{args.method}-s{args.seed}" + ("-full" if args.full else "")
    if args.split != "test":
        arm += "-" + args.split
    if args.arm_suffix:
        arm += "-" + args.arm_suffix
    db = Ledger(args.output / "ledger.sqlite", args.max_cost_usd)
    tokens = MiniTokens(args.tokenizer_dir)
    if profile[1] == "OpenAI":
        router = OpenAIRouter(
            db,
            key_from_file(args.env_file, "OPENAI_API_KEY"),
            *profile[:3],
            tokens,
            args.seed,
            profile[3],
            service_tier=profile[4],
            unit_prices=OPENAI_PRICES[profile[0]],
        )
    else:
        router = Router(
            db,
            key_from_file(args.env_file),
            *profile[:3],
            tokens,
            args.seed,
            profile[3],
            service_tier=profile[4],
        )
    protocol = {
        "version": 1,
        "model": profile[0],
        "provider": profile[1],
        "tier": profile[4],
        "method": args.method,
        "seed": args.seed,
        **(
            {"sampling": "provider default", "seed_sent": False}
            if profile[1] == "OpenAI"
            else {"temperature": 0.6, "top_p": 0.95}
        ),
        "effort": profile[3],
        "split": args.split,
        "include_512k": args.full,
        **({"core_limits": limits} if limits else {}),
        **({"conform_final": True} if args.conform_final else {}),
    }
    text_followups = args.model == "frontier" and args.method == "rlm"
    if text_followups:
        protocol["console_protocol"] = GEMINI_CONSOLE
    db.record_setting("protocol/" + arm, encode(protocol).decode())
    args.output.mkdir(parents=True, exist_ok=True)
    items = [
        it
        for it in load_items(
            args.eval_root,
            args.section,
            args.split,
            args.full,
            limits,
            args.conform_final,
        )
        if (not args.only or it["id"] in args.only) and not it.get("skip_reason")
    ]
    if args.limit:
        items = items[: args.limit]
    with closing(db.connect()) as c:
        done = {
            key: sig
            for key, sig in c.execute(
                "select id,signature from results where arm=? and error is null", (arm,)
            )
        }

    def one(it):
        start = time.monotonic()
        refs = []
        sig = hashlib.sha256(encode(it)).hexdigest()
        if it["id"] in done:
            if done[it["id"]] != sig:
                raise RuntimeError("Saved item no longer matches manifest.")
            return "saved"

        def ask(msgs, *, role, tools=None, max_tokens=None):
            return router.call(
                msgs, role, max_tokens or it.get("max_tokens", 1024), tools, refs
            )

        try:
            if it["suite"] not in DOCUMENT_METHODS:
                msg = ask(
                    direct_messages(it),
                    role="direct",
                    tools=it.get("tools"),
                    max_tokens=it["max_tokens"],
                )
                if msg.get("_response_status") in (
                    "invalid_tool_envelope",
                    "provider_content_block",
                ):
                    raw = ""
                    trace = {
                        "path": "direct_guard",
                        "status": msg["_response_status"],
                        "native_finish_reason": msg.get("_native_finish_reason"),
                    }
                else:
                    raw = direct_response(it, msg)
                    trace = {"path": "direct_guard", "status": "final"}
            else:
                raw, trace = run_method(
                    args.method, it, ask, tokens, text_followups=text_followups
                )
            db.result(arm, it, sig, raw, trace, refs, time.monotonic() - start, None)
            return "ok"
        except Exception as exc:
            db.result(
                arm, it, sig, None, {}, refs, time.monotonic() - start, str(exc)[:1200]
            )
            raise

    print(arm, args.section, len(items), "eligible items", flush=True)
    items_iter = iter(items)
    count = failed = 0
    errors = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}

        def new_task():
            it = next(items_iter, None)
            if it is None:
                return False
            active[pool.submit(one, it)] = it["id"]
            return True

        for _ in range(args.workers):
            new_task()
        stop = None
        while active:
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for fut in ready:
                uid = active.pop(fut)
                try:
                    fut.result()
                except Exception as exc:
                    err = str(exc)
                    failed += 1
                    tag = err.split(":")[0]
                    errors[tag] = errors.get(tag, 0) + 1
                    print("ERROR", uid, repr(err[:300]), flush=True)
                    if (
                        isinstance(exc, BudgetStop)
                        or errors[tag] >= 3
                        or not isinstance(exc, ProviderError)
                    ):
                        stop = err
                count += 1
                if count % 50 == 0:
                    print(arm, count, "/", len(items), failed, "errors", flush=True)
            if not stop:
                while len(active) < args.workers and new_task():
                    pass
        if stop or failed:
            raise SystemExit(
                f"Stopped with {failed} incomplete items: {stop or errors}"
            )
    print(arm, "complete", len(items), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--tokenizer-dir", required=True, type=Path)
    p.add_argument("--max-cost-usd", type=float, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument(
        "--method", choices=METHODS, required=True
    )
    p.add_argument("--split", choices=["dev", "test", "fresh"], default="test")
    p.add_argument("--section", choices=["all", "core", "external"], default="all")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--full", action="store_true", help="Include the 512k packages.")
    p.add_argument("--only", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--effort", help="Override the profile's reasoning effort, such as minimal."
    )
    p.add_argument("--answer-tokens", type=int, help="Contract answer output limit.")
    p.add_argument("--root-tokens", type=int, help="RLM output limit per root turn.")
    p.add_argument("--map-tokens", type=int, help="Fixed-chunk reader output limit.")
    p.add_argument("--reader-tokens", type=int, help="RLM reader output limit.")
    p.add_argument("--arm-suffix", help="Label for runs with changed settings.")
    p.add_argument(
        "--window",
        type=int,
        help="Context window for truncated and RLM, in Mini tokens (default 32768).",
    )
    p.add_argument(
        "--conform-final",
        action="store_true",
        help="Convert number strings in integer fields and wrap a lone object "
        "when a list is required, before the answer is saved (all methods).",
    )
    args = p.parse_args()
    if args.window is not None and not 2048 <= args.window <= 32768:
        p.error("Select a window between 2048 and 32768 tokens.")
    if args.window is not None and args.method == "fixed":
        p.error("The fixed method keeps its 8192-token chunks and 32768-token window.")
    for name in ("answer_tokens", "root_tokens", "map_tokens", "reader_tokens"):
        value = getattr(args, name)
        if value is not None and not 64 <= value <= 16384:
            p.error("Output limits must be between 64 and 16384 tokens.")
    if args.workers < 1 or args.workers > 64:
        p.error("Select between 1 and 64 workers.")
    execute(args)


if __name__ == "__main__":
    main()
