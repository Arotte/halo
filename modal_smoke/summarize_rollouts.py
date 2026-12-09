"""Summarize smoke-test rollouts per effort (pass rate, mean score, tokens and model time per trace, FINAL count),
and score the base Mini OpenRouter 8k-window RLM dev run on the same questions.

    python summarize_rollouts.py RUN_DIR [--baseline PREDICTIONS.jsonl] > summary.json
"""
import argparse
import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

WORK = Path("C:/proj/halo-competition/halo-private-work")
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "eval"))
from train_data.pick import passes  # noqa: E402


def unpack(blob):
    return json.loads(gzip.decompress(blob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--baseline", type=Path)
    args = ap.parse_args()
    traces = [json.loads(line) for line in (args.run / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    calls = defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0, "reasoning": 0, "seconds": 0.0})
    db = sqlite3.connect(args.run / "ledger.sqlite")
    t_first, t_last = None, None
    for role, started, ended, request, answer in db.execute(
            "select role, started, ended, request, answer from calls where state='done'"):
        effort = (unpack(request).get("chat_template_kwargs") or {}).get("reasoning_effort")
        usage = unpack(answer).get("usage") or {} if answer else {}
        c = calls[effort]
        c["calls"] += 1
        c["prompt"] += usage.get("prompt_tokens") or 0
        c["completion"] += usage.get("completion_tokens") or 0
        c["reasoning"] += ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        c["seconds"] += (ended or started) - started
        t_first = min(t_first or started, started)
        t_last = max(t_last or 0, ended or started)
    out = {"run": str(args.run), "traces": len(traces), "wall_s_all_calls": round((t_last or 0) - (t_first or 0)),
           "by_effort": {}}
    for effort in sorted({t["effort"] for t in traces}):
        group = [t for t in traces if t["effort"] == effort]
        c = calls[effort]
        n = len(group)
        out["by_effort"][effort] = {
            "traces": n,
            "pass_rate": round(sum(passes(t, 1) for t in group) / n, 3),
            "mean_score": round(sum(t["score"]["score"] for t in group) / n, 3),
            "final": sum(t["status"] == "final" for t in group),
            "status": {s: sum(t["status"] == s for t in group) for s in sorted({t["status"] for t in group})},
            "mean_root_calls": round(sum(t["root_calls"] or 0 for t in group) / n, 2),
            "completion_tokens_per_trace": round(c["completion"] / n),
            "prompt_tokens_per_trace": round(c["prompt"] / n),
            "model_seconds_per_trace": round(c["seconds"] / n, 1),
            "calls_per_trace": round(c["calls"] / n, 2),
            "by_task_mean_score": {task: round(sum(t["score"]["score"] for t in group if t["task"] == task) /
                                               max(1, sum(t["task"] == task for t in group)), 3)
                                   for task in sorted({t["task"] for t in group})},
        }
    if args.baseline:
        from train_data.rollout import documents, load_split
        from halo_eval.scoring import contracts as scorer
        folder, catalog, gold = load_split("dev")
        base = {(r["id"], r["task"]): r["answer"] for r in map(json.loads, args.baseline.read_text(encoding="utf-8").splitlines()) if r}
        scores = {}
        for t in traces:
            key = (t["package"], t["task"])
            if key in base and key not in scores:
                scores[key] = scorer.score(t["task"], base[key], gold[t["package"]]["answers"][t["task"]],
                                           documents(folder, catalog[t["package"]]))
        n = len(scores)
        out["baseline"] = {"file": str(args.baseline), "questions": n,
                           "mean_score": round(sum(s["score"] for s in scores.values()) / max(1, n), 3),
                           "pass_rate": round(sum(1 for (p, task), s in scores.items() if s["format_valid"] and s["quotes_valid"] and (s["score"] >= 0.8 if task in ("R2", "C3") else s["score"] == 1.0)) / max(1, n), 3),
                           "by_task_mean_score": {task: round(sum(s["score"] for (p, tk), s in scores.items() if tk == task) / max(1, sum(tk == task for (p, tk) in scores)), 3)
                                                  for task in sorted({tk for (p, tk) in scores})}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
