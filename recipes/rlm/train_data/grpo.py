"""Make the data for one offline GRPO round from scored rollouts of the current model.

A round is: sample, score, train. rollout.py does the sampling and scoring; this file does
the two steps around it.

1. Choose the questions for the next round, from the current model's own earlier samples:

    python -m train_data.grpo questions --traces OUT/s0-base/traces.jsonl --out OUT/r1-questions.txt --n 550

   It takes every question the model got partly right (at least one fully correct run and at
   least one wrong run), then fills up to --n with questions it never got right. Questions it
   always gets right teach nothing. The file feeds rollout.py --only-ids.

2. Sample: rollout.py --only-ids OUT/r1-questions.txt --efforts low low low low low low low low
   (8 runs per question, from the newest merged model on vLLM).

3. Turn the scored runs into Halo offline GRPO groups:

    python -m train_data.grpo groups --traces OUT/r1/traces.jsonl --out OUT/grpo-r1

   One row per question (and effort): "prompt" (system and question), "completions" (each run's
   messages after the question), "rewards" (one number per run), plus "tools" and
   "reasoning_effort" columns. Halo turns the rewards into group-relative advantages
   (advantage_method) and drops groups whose rewards are all equal (drop_degenerate_groups).
   Writes OUT/grpo.jsonl and OUT/stats.json.

Reward of one run (training-plan-detailed, step S1):
    task score from the evaluation scorer, 0 to 1
    - 0.5 if the run did not end with FINAL (turn limit, context limit, invalid tool call)
    - 0.5 for a false flag on a clean contract (C3 flags a risk where none applies;
      C6 names an override where none exists)
    - 0.02 for each root turn above 5

Note: a completion is a multi-turn message list that includes the console output. Halo's
offline GRPO trains every completion token unless the masking patch is applied (see the plan),
so train on this file only with that patch.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from .pick import passes  # noqa: E402

FREE_TURNS = 5
TURN_COST = 0.02
NO_FINAL = 0.5
FALSE_FLAG = 0.5


def read_traces(paths):
    rows, metas = [], []
    for path in paths:
        meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
        if meta["split"] != "train":
            raise ValueError(f"{path} is from split {meta['split']}; GRPO data comes only from the train split.")
        metas.append(meta)
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows, metas


def false_flag(row, gold):
    answer = row["answer"]
    if row["task"] == "C3":
        return gold == [] and isinstance(answer, list) and len(answer) > 0
    if row["task"] == "C6":
        return gold.get("override_id") is None and isinstance(answer, dict) and answer.get("override_id") is not None
    return False


def reward(row, gold):
    value = float(row["score"]["score"])
    if row["status"] != "final":
        value -= NO_FINAL
    if false_flag(row, gold):
        value -= FALSE_FLAG
    value -= TURN_COST * max(0, (row["root_calls"] or 0) - FREE_TURNS)
    return round(value, 4)


def questions(args):
    rows, _ = read_traces(args.traces)
    excluded = set(args.exclude.read_text(encoding="utf-8").split()) if args.exclude else set()
    runs = defaultdict(list)
    for row in rows:
        if row["id"] not in excluded:
            runs[row["id"]].append(passes(row, args.max_errors))
    mixed = sorted(q for q, ok in runs.items() if any(ok) and not all(ok))
    never = sorted(q for q, ok in runs.items() if not any(ok))
    rng = random.Random(args.seed)
    rng.shuffle(mixed)
    rng.shuffle(never)
    chosen = (mixed + never)[: args.n]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(q + "\n" for q in sorted(chosen)))
    print(json.dumps({"questions_seen": len(runs), "partly_right": len(mixed), "never_right": len(never),
                      "always_right": len(runs) - len(mixed) - len(never), "excluded": len(excluded),
                      "chosen": len(chosen), "chosen_partly_right": min(len(mixed), len(chosen))}))


def completion(row, with_reasoning):
    """A run's messages after the question; with_reasoning puts each assistant turn's reasoning back as
    reasoning_content, so the trained tokens are the ones the model sampled (thinking, then the call)."""
    out, turn = [], 0
    for m in row["messages"][2:]:
        m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")}
        if m["role"] == "assistant":
            if with_reasoning and turn < len(row["reasoning"]) and row["reasoning"][turn]:
                m["reasoning_content"] = row["reasoning"][turn]
            turn += 1
        out.append(m)
    return out


def groups(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a new output directory: " + str(args.out))
    rows, metas = read_traces(args.traces)
    gold = {}
    for line in args.gold.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            gold[row["id"]] = row
    tools = metas[0]["tools"]
    by_group = defaultdict(list)
    for row in rows:
        if len(row["messages"]) < 3:
            continue  # no model turn was recorded
        by_group[(row["id"], row["effort"])].append(row)
    out, rewards_all, sizes, skipped = [], [], Counter(), Counter()
    for (qid, effort), runs in sorted(by_group.items()):
        runs.sort(key=lambda r: r["sample"])
        prompt = runs[0]["messages"][:2]
        if any(r["messages"][:2] != prompt for r in runs):
            raise ValueError(f"Runs of {qid} do not share one prompt.")
        target = gold[runs[0]["package"]]["answers"][runs[0]["task"]]
        rewards = [reward(r, target) for r in runs]
        if len(runs) < args.min_group:
            skipped["too_few_runs"] += 1
            continue
        if len(set(rewards)) == 1:
            skipped["all_rewards_equal"] += 1
            if not args.keep_equal:
                continue
        completions = [completion(r, args.reasoning) for r in runs]
        out.append({"prompt": prompt, "completions": completions, "rewards": rewards, "tools": tools,
                    "reasoning_effort": effort, "id": qid, "task": runs[0]["task"]})
        rewards_all += rewards
        sizes[len(runs)] += 1
    args.out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    (args.out / "grpo.jsonl").write_bytes(data.encode("utf-8"))  # bytes: stats.json holds its sha256
    stats = {"inputs": [str(p) for p in args.traces], "runs": len(rows), "groups": len(out),
             "skipped": dict(skipped), "group_sizes": {str(k): v for k, v in sorted(sizes.items())},
             "mean_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
             "groups_by_task": dict(Counter(r["task"] for r in out)), "with_reasoning": args.reasoning,
             "reward": {"free_turns": FREE_TURNS, "turn_cost": TURN_COST, "no_final": NO_FINAL, "false_flag": FALSE_FLAG},
             "sha256": hashlib.sha256(data.encode()).hexdigest()}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({k: stats[k] for k in ("runs", "groups", "skipped", "mean_reward")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("questions", help="Choose the questions for the next round.")
    q.add_argument("--traces", type=Path, nargs="+", required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--n", type=int, default=550)
    q.add_argument("--max-errors", type=int, default=1)
    q.add_argument("--seed", type=int, default=17)
    q.add_argument("--exclude", type=Path, help="Question IDs to leave out, one per line (e.g. an SFT eval hold-out).")
    g = sub.add_parser("groups", help="Write Halo offline GRPO groups.")
    g.add_argument("--traces", type=Path, nargs="+", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--gold", type=Path, default=ROOT / "eval" / "data" / "contracts" / "train" / "private" / "gold.jsonl",
                   help="Gold answers of the train split.")
    g.add_argument("--min-group", type=int, default=4, help="Skip questions with fewer finished runs.")
    g.add_argument("--keep-equal", action="store_true", help="Keep groups whose rewards are all equal.")
    g.add_argument("--reasoning", action="store_true", help="Keep each assistant turn's reasoning (reasoning_content).")
    args = ap.parse_args()
    questions(args) if args.cmd == "questions" else groups(args)


if __name__ == "__main__":
    main()
