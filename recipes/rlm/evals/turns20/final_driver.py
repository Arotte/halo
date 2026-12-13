"""Turn-cap rerun of the final eval (--max-turns; 10 = the original, the only change). Seed rerun of the final eval (--seed; seed 17 = the original). Final eval, inside the GPU container: one split of contracts, or the public suites, against a local vLLM server.

Same RLM, settings and scorer as E1/E2/E3 (train_data.rollout.run_one: low effort, temperature 0.6, top-p 0.95,
request seed 17000). rollout.main refuses test/fresh because it makes training data; this is evaluation only, so it
calls run_one itself. Suites: halo_eval.run's path (RLM method for document suites, window 32768; direct otherwise).
"""
import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="/work"); ap.add_argument("--tokenizer-dir", required=True)
ap.add_argument("--what", choices=["test", "fresh", "dev", "suites"], required=True)
ap.add_argument("--output", type=Path, required=True); ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--workers", type=int, default=64); ap.add_argument("--limit", type=int)
ap.add_argument("--mock", action="store_true")
ap.add_argument("--seed", type=int, default=17)
ap.add_argument("--max-turns", type=int, default=10)
a = ap.parse_args()
sys.path.insert(0, a.work)
from train_data import rollout, vllm_router                      # noqa: E402
from halo_eval.chat import direct_messages                       # noqa: E402
from halo_eval.datasets import load_items                        # noqa: E402
from halo_eval.datasets.external import external_items           # noqa: E402
from halo_eval.methods import run_method                         # noqa: E402
from halo_eval.models.ledger import Ledger                       # noqa: E402
from halo_eval.models.tokenizer import MiniTokens                # noqa: E402
from halo_eval.agent import loop as _loop                         # noqa: E402
_loop.MAX_TURNS = a.max_turns
print("MAX_TURNS", _loop.MAX_TURNS, flush=True)

SEED, TEMPERATURE, TOP_P, EFFORT = a.seed, 0.6, 0.95, "low"
SUITES = ("gsm8k", "ifeval", "mmlu_pro", "contractnli", "cuad", "oolong_trec_coarse", "oolong_pairs", "s_niah")
DOC = {"contractnli", "cuad", "oolong_trec_coarse", "oolong_pairs", "s_niah"}
R = vllm_router.VLLMRouter
_build = R.build_payload
def build_payload(self, *x, **k):
    return {**_build(self, *x, **k), "top_p": TOP_P}
R.build_payload = build_payload
if a.mock:
    R.call = lambda self, *x, **k: {"role": "assistant", "content": "[]"}

a.output.mkdir(parents=True, exist_ok=True)
out_path = a.output / "traces.jsonl"
tokens = MiniTokens(Path(a.tokenizer_dir))
if a.what == "suites":
    items = [i for i in external_items(rollout.EVAL) if i["suite"] in SUITES and not i.get("skip_reason")]
else:
    folder, catalog, gold = rollout.load_split(a.what)
    items = list(load_items(rollout.EVAL, "core", a.what, True, rollout.LIMITS, True))
    items.sort(key=lambda i: i["bin"])          # 512k last, so a budget stop cuts that bin first
if a.limit:
    items = items[:: max(1, len(items) // a.limit)][: a.limit]


def one(it, ledger):
    if a.what != "suites":
        return rollout.run_one(it, 0, EFFORT, SEED * 1000, SimpleNamespace(url=a.url, temperature=TEMPERATURE),
                               ledger, tokens, folder, catalog, gold)
    router = R(ledger, a.url, tokens, SEED, EFFORT, temperature=TEMPERATURE)
    def ask(msgs, *, role, tools=None, max_tokens=None):
        return router.call(msgs, role, max_tokens or it.get("max_tokens", 1024), tools, [])
    if it["suite"] in DOC:
        raw, trace = run_method("rlm", it, ask, tokens)
    else:
        raw = ask(direct_messages(it), role="direct", max_tokens=it["max_tokens"]).get("content") or ""
        trace = {"status": "final", "route": "direct", "root_calls": 1}
    return {"id": it["id"], "suite": it["suite"], "raw": raw, "status": trace.get("status"),
            "route": trace.get("route"), "root_calls": trace.get("root_calls")}


def done_ids():
    return {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()} if out_path.exists() else set()

(a.output / "meta.json").write_text(json.dumps({
    "what": a.what, "questions": len(items), "seed": SEED, "effort": EFFORT, "temperature": TEMPERATURE,
    "top_p": TOP_P, "max_turns": a.max_turns, "limits": rollout.LIMITS if a.what != "suites" else "halo_eval defaults (window 32768)",
    "workers": a.workers}, indent=1))
(a.output / "total.txt").write_text(str(len(items)))
todo = []
for attempt in range(3):
    # The ledger never re-sends a failed request, so each attempt has its own.
    n = 0
    while (a.output / f"ledger-{n}.sqlite").exists():
        n += 1
    had = done_ids()
    todo = [i for i in items if i["id"] not in had]
    if not todo:
        break
    ledger, failed = Ledger(a.output / f"ledger-{n}.sqlite", 1e9), 0
    print(a.what, "attempt", attempt, len(todo), "of", len(items), "to run", flush=True)
    with open(out_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one, it, ledger): it["id"] for it in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n"); fh.flush()
            except Exception as exc:
                failed += 1
                print("ERROR", futs[f], repr(str(exc)[:300]), flush=True)
            if k % 100 == 0:
                print(k, "/", len(todo), failed, "failed", flush=True)
    if failed > 0.2 * len(todo):
        print("too many failures; not retrying", flush=True)
        break
left = len(items) - len(done_ids() & {i["id"] for i in items})
print("complete;", left, "missing", flush=True)
sys.exit(3 if left else 0)
