"""Run the RLM on the training split against a vLLM server, and score every trace.

    python -m train_data.rollout --url http://HOST:8000 --tokenizer-dir PATH/mini-tokenizer \
        --output runs/train-rollouts/s0-base --workers 32

This is the evaluation's own RLM (halo_eval.methods.run_method, method "rlm") with the
evaluation's 8k-window settings, so the traces have the same format as the dev runs. Each
question runs once per entry in --efforts, each with its own seed. The default
"low low low low" gives 4 samples per question, all at low reasoning effort. The 9 Dec smoke
test on 20 dev questions: low effort 30% fully correct (mean 0.46), high effort 15% (mean 0.20,
most traces ran out of turns) at nearly twice the tokens, so training samples use low.

Output (one JSON object per line) in OUTPUT/traces.jsonl:
  id, package, task, bin, contract_type, sample, effort, seed
  status, root_calls, console_errors, reader_calls, peak_root_prompt_tokens
  answer (the decoded FINAL), score (the evaluation scorer's result for it)
  messages (the whole root conversation: system, question, assistant turns, tool results)
  reasoning (the reasoning text of each assistant turn, in order; empty when not returned)
OUTPUT/meta.json records the settings and the tool definitions. A run can resume: lines
already written are skipped. Model calls are cached in OUTPUT/ledger.sqlite.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
sys.path.insert(0, str(EVAL))

from halo_eval.agent.prompts import TOOLS  # noqa: E402
from halo_eval.datasets import load_items  # noqa: E402
from halo_eval.methods import run_method  # noqa: E402
from halo_eval.models.ledger import Ledger  # noqa: E402
from halo_eval.models.tokenizer import MiniTokens  # noqa: E402
from halo_eval.report import decode_answer  # noqa: E402
from halo_eval.scoring import contracts as scorer  # noqa: E402

from .vllm_router import VLLMRouter  # noqa: E402

# The settings of the 8k-window RLM dev run (9 Dec): window 8192, root 2048, reader 1024, answer 2048.
LIMITS = {"window": 8192, "max_tokens": 2048, "root_tokens": 2048, "reader_tokens": 1024}


def load_split(split):
    folder = EVAL / "data" / "contracts" / split
    gold = {}
    with open(folder / "private" / "gold.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            gold[row["id"]] = row
    catalog = {}
    for line in (folder / "catalog.jsonl").read_text().splitlines():
        row = json.loads(line)
        catalog[row["id"]] = row
    return folder, catalog, gold


def documents(folder, row):
    with gzip.open(folder / row["path"], "rt", encoding="utf-8") as fh:
        return {d["document_id"]: d["text"] for d in json.load(fh)["documents"]}


def run_one(item, sample, effort, seed, args, ledger, tokens, folder, catalog, gold):
    router = VLLMRouter(ledger, args.url, tokens, seed, effort, temperature=args.temperature)
    root_calls = []

    def ask(msgs, *, role, tools=None, max_tokens=None):
        reply = router.call(msgs, role, max_tokens or item.get("max_tokens", 1024), tools, [])
        if role == "rlm_root":
            root_calls.append((msgs, reply))
        return reply

    raw, trace = run_method("rlm", item, ask, tokens)
    if root_calls:
        last_msgs, last_reply = root_calls[-1]
        final = {"role": "assistant", "content": last_reply.get("content") or ""}
        if last_reply.get("tool_calls"):
            final["tool_calls"] = last_reply["tool_calls"]
        conversation = list(last_msgs) + [final]
    else:
        conversation = []
    answer = decode_answer(raw)
    package = catalog[item["package"]]
    score = scorer.score(item["task"], answer, gold[item["package"]]["answers"][item["task"]],
                         documents(folder, package))
    errors = sum(1 for t in trace.get("turns", []) for a in t.get("actions", []) if a.get("error"))
    return {
        "id": item["id"], "package": item["package"], "task": item["task"], "bin": item["bin"],
        "contract_type": package.get("contract_type"), "sample": sample, "effort": effort, "seed": seed,
        "status": trace.get("status"), "route": trace.get("route"), "root_calls": trace.get("root_calls"),
        "console_errors": errors, "reader_calls": trace.get("reader_calls", 0),
        "peak_root_prompt_tokens": trace.get("peak_root_prompt_tokens"),
        "answer": answer, "score": score, "messages": conversation,
        "reasoning": [reply.get("_reasoning", "") for _, reply in root_calls],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="vLLM server, such as http://localhost:8000")
    ap.add_argument("--tokenizer-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--split", default="train", help="Only 'train' for training data; 'dev' only for the smoke test.")
    ap.add_argument("--efforts", nargs="+", default=["low", "low", "low", "low"])
    ap.add_argument("--seed", type=int, default=17, help="Sample k uses seed*1000+k.")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, help="Only the first N questions (smoke tests).")
    ap.add_argument("--only-ids", type=Path, help="A file with one question ID per line (GRPO prompt lists).")
    args = ap.parse_args()
    if args.split in ("test", "fresh"):
        ap.error("Never sample the locked test or fresh splits for training.")
    folder, catalog, gold = load_split(args.split)
    items = list(load_items(EVAL, "core", args.split, True, LIMITS, True))
    if args.only_ids:
        wanted = set(args.only_ids.read_text().split())
        items = [it for it in items if it["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"split": args.split, "limits": LIMITS, "efforts": args.efforts, "seed": args.seed,
            "temperature": args.temperature, "url": args.url, "tools": TOOLS, "questions": len(items)}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    out_path = args.output / "traces.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["id"], row["sample"]))
    ledger = Ledger(args.output / "ledger.sqlite", 1e9)  # calls cost 0; the cap never applies
    tokens = MiniTokens(args.tokenizer_dir)
    jobs = [(it, k, effort, args.seed * 1000 + k) for it in items for k, effort in enumerate(args.efforts)
            if (it["id"], k) not in done]
    print(f"{len(items)} questions x {len(args.efforts)} samples; {len(jobs)} to run", flush=True)
    lock = threading.Lock()
    failed = 0
    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, it, k, e, s, args, ledger, tokens, folder, catalog, gold): (it["id"], k)
                   for it, k, e, s in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # one failed trace must not stop the batch
                failed += 1
                print("ERROR", futures[fut], repr(str(exc)[:300]), flush=True)
                continue
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if n % 100 == 0:
                print(n, "/", len(jobs), "done,", failed, "failed", flush=True)
    print("complete;", failed, "failed. Rerun the same command to retry them.", flush=True)


if __name__ == "__main__":
    main()
