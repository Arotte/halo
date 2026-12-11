"""Turn scored rollouts into the SFT dataset (rejection sampling), and report pass rates.

    python -m train_data.pick --traces runs/train-rollouts/s0-base/traces.jsonl \
        --out train_data/out/sft-v1 [--format turns|trace] [--chat chat.jsonl --chat-share 0.15]

Steps (training-data-ste.md, section 5, steps 6 to 9):
 1. Keep a trace only if all are true:
      - the answer is fully correct: score 1.0 for R1, C1 and C6, and F1 >= 0.8 for R2 and C3,
        with a valid format and valid quotes (the evaluation scorer decides all of this);
      - the RLM ended with FINAL (status "final"), not the turn limit or the context limit;
      - the trace has at most --max-errors console errors (default 1).
 2. For each question, keep at most --per-question traces (default 2): the fewest root turns
    first, then the fewest generated characters. Where a low-effort and a high-effort trace
    are both correct, the shorter one wins, so high effort survives only where it helped.
 3. Balance the tasks: a task below its share (1/5 of the rows) is repeated, up to twice its
    own count. C1 "not_in_contract" rows are repeated first.
 4. Add general chat rows (--chat, a JSONL of {"messages": [...]}) at --chat-share of the total.
 5. Write OUT/sft.jsonl and OUT/stats.json. stats.json has pass rates by effort, task, length
    and contract type, before and after the filter.

Row formats (Halo SFT, conversation column "messages", tools column "tools",
reasoning-effort column "reasoning_effort"):
  turns  one row per assistant turn: the conversation up to that turn, with that turn's reasoning
         in "reasoning_content". Train with train_on_last_assistant_only: true. This matches what
         the model sees at inference (earlier reasoning is not in its context). Default.
  trace  one row per trace: the whole conversation, no reasoning. Fewer tokens.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

PARTIAL_TASKS = ("R2", "C3")


def passes(row, max_errors):
    s = row["score"]
    good = s["format_valid"] and s["quotes_valid"] and (
        s["score"] >= 0.8 if row["task"] in PARTIAL_TASKS else s["score"] == 1.0)
    return bool(good and row["status"] == "final" and row["console_errors"] <= max_errors and row["messages"])


def size(row):
    text = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or ""))
               for m in row["messages"] if m["role"] == "assistant")
    return (row["root_calls"] or 0, text + sum(len(r) for r in row["reasoning"]))


def rows_for(trace, tools, fmt):
    messages = [{k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")}
                for m in trace["messages"]]
    base = {"tools": tools, "reasoning_effort": trace["effort"], "source": trace["id"],
            "sample": trace["sample"], "task": trace["task"]}
    if fmt == "trace":
        return [dict(base, messages=messages)]
    out = []
    turn = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = [dict(x) for x in messages[: i + 1]]
        reasoning = trace["reasoning"][turn] if turn < len(trace["reasoning"]) else ""
        if reasoning:
            prefix[-1]["reasoning_content"] = reasoning
        out.append(dict(base, messages=prefix, turn=turn + 1))
        turn += 1
    return out


def rates(rows, key, ok):
    total, good = Counter(), Counter()
    for r in rows:
        total[key(r)] += 1
        good[key(r)] += int(ok(r))
    return {str(k): {"traces": total[k], "kept": good[k], "rate": round(good[k] / total[k], 3)} for k in sorted(total)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=("turns", "trace"), default="turns")
    ap.add_argument("--per-question", type=int, default=2)
    ap.add_argument("--max-errors", type=int, default=1)
    ap.add_argument("--chat", type=Path, help="General chat rows, JSONL with a messages field.")
    ap.add_argument("--chat-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a new output directory: " + str(args.out))
    rng = random.Random(args.seed)
    traces = []
    tools = None
    for path in args.traces:
        meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
        if meta["split"] != "train":
            raise ValueError(f"{path} is from split {meta['split']}; SFT data comes only from the train split.")
        tools = tools or meta["tools"]
        traces += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [t for t in traces if passes(t, args.max_errors)]

    # 2. at most N per question, shortest first
    by_question = defaultdict(list)
    for t in ok:
        by_question[t["id"]].append(t)
    picked = []
    for qid in sorted(by_question):
        picked += sorted(by_question[qid], key=size)[: args.per_question]

    # 3. balance the tasks (repeat rows of tasks under their share, abstains first)
    by_task = defaultdict(list)
    for t in picked:
        by_task[t["task"]].append(t)
    share = len(picked) / 5
    balanced = list(picked)
    repeats = Counter()
    for task, group in sorted(by_task.items()):
        need = int(min(share, 2 * len(group))) - len(group)
        if need <= 0:
            continue
        order = sorted(group, key=lambda t: (t["answer"] or {}).get("verdict") != "not_in_contract"
                       if isinstance(t["answer"], dict) else True)
        for i in range(need):
            balanced.append(order[i % len(order)])
            repeats[task] += 1

    rows = [r for t in balanced for r in rows_for(t, tools, args.format)]
    chat_rows = []
    if args.chat:
        pool = [json.loads(line) for line in args.chat.read_text(encoding="utf-8").splitlines() if line.strip()]
        want = round(len(rows) * args.chat_share / (1 - args.chat_share))
        chat_rows = [{"messages": r["messages"], "source": "chat"} for r in rng.sample(pool, min(want, len(pool)))]
    final = rows + chat_rows
    rng.shuffle(final)

    args.out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final)
    (args.out / "sft.jsonl").write_bytes(data.encode("utf-8"))  # bytes: stats.json holds its sha256
    keep = lambda t: passes(t, args.max_errors)  # noqa: E731
    stats = {
        "inputs": [str(p) for p in args.traces], "format": args.format, "traces": len(traces),
        "passed_filter": len(ok), "questions_with_a_pass": len(by_question),
        "questions": len({t["id"] for t in traces}), "picked_traces": len(picked),
        "repeated_for_balance": dict(repeats), "contract_rows": len(rows), "chat_rows": len(chat_rows),
        "sha256": hashlib.sha256(data.encode()).hexdigest(),
        "pass_rate": {
            "by_effort": rates(traces, lambda t: t["effort"], keep),
            "by_task": rates(traces, lambda t: t["task"], keep),
            "by_bin": rates(traces, lambda t: t["bin"], keep),
            "by_contract_type": rates(traces, lambda t: t["contract_type"], keep),
            "by_task_and_effort": rates(traces, lambda t: f"{t['task']}/{t['effort']}", keep),
        },
        "picked_by_effort": dict(Counter(t["effort"] for t in picked)),
        "picked_by_task": dict(Counter(t["task"] for t in picked)),
        "mean_root_turns_picked": round(sum(t["root_calls"] or 0 for t in picked) / max(1, len(picked)), 2),
        "status_counts": dict(Counter(t["status"] for t in traces)),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({k: stats[k] for k in ("traces", "passed_filter", "picked_traces", "contract_rows", "chat_rows")}))
    print("pass rate by effort:", json.dumps(stats["pass_rate"]["by_effort"]))


if __name__ == "__main__":
    main()
