"""Round 2's GRPO groups from scored rollouts: train_data.grpo groups (with reasoning), then the leak guard.

    python groups_r2.py WORK TRACES OUT HASHES    # WORK: the halo-private-work tree (holds eval/ and train_data/)

Drops each completion with a tool call whose argument text is not a JSON object (cut off at the token limit; Halo's
renderer refuses it). Drops every group whose text matches an evaluation sentence template, lists the dropped ids in OUT/stats.json, then
runs the full guard on what is left (evaluation hashes, contamination audit, template scan) and exits non-zero on any
failure.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

work, traces, out, hashes = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
subprocess.run([sys.executable, "-X", "utf8", "-m", "train_data.grpo", "groups", "--traces", str(traces),
                "--out", str(out), "--reasoning"], cwd=work, check=True)
sys.path.insert(0, work)
from train_data import guard  # noqa: E402

guard.HASHES = hashes
patterns = guard.eval_sentences()


def renders(completion):
    for message in completion:
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            except ValueError:
                return False
            if not isinstance(parsed, dict):
                return False
    return True


def clean(line, cut):
    """The row without its unrenderable completions; None if fewer than 4 runs or no reward spread is left."""
    row = json.loads(line)
    good = [k for k, c in enumerate(row["completions"]) if renders(c)]
    if len(good) == len(row["completions"]):
        return line
    cut.append({"id": row["id"], "samples": [k for k in range(len(row["completions"])) if k not in good]})
    for key in ("completions", "rewards"):
        row[key] = [row[key][k] for k in good]
    if len(good) < 4 or len(set(row["rewards"])) == 1:
        return None
    return json.dumps(row, ensure_ascii=False)


rows_path = out / "grpo.jsonl"
kept, dropped, cut = [], [], []
for line in rows_path.read_bytes().decode("utf-8").split("\n"):
    line = clean(line, cut) if line else None
    if line:
        hit = guard.leaks(line, patterns)
        (dropped.append({"id": json.loads(line)["id"], "patterns": hit}) if hit else kept.append(line))
data = "".join(line + "\n" for line in kept).encode("utf-8")
rows_path.write_bytes(data)
rewards = [json.loads(line)["rewards"] for line in kept]
flat = [r for group in rewards for r in group]
stats = json.loads((out / "stats.json").read_text())
by_task = {}
for line in kept:
    task = json.loads(line)["task"]
    by_task[task] = by_task.get(task, 0) + 1
stats.update(groups=len(kept), leak_guard_dropped=dropped, bad_tool_call_dropped=cut, groups_by_task=by_task,
             mean_reward=round(sum(flat) / len(flat), 4), sha256=hashlib.sha256(data).hexdigest())
(out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
guard.check(argparse.Namespace(train=Path(work) / "eval/data/contracts/train", rows=[rows_path],
                               out=out / "guard.json"))
print(json.dumps({"groups": len(kept), "dropped": dropped, "cut": cut}))
