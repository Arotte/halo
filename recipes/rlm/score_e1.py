"""Score the E1 dev gate: base vs M1, both from train_data.rollout traces (one low-effort sample per dev question).

    python recipes/rlm/score_e1.py C:/proj/halo-workdir/evals/e1

Reads E1/{base,m1}/traces.jsonl and ledger.sqlite (from halo-runs:/evals/e1). Scores every answer with halo_eval's own
report code (core_answers + core_summary: the frozen scorer, C3 headline = mean of the 32k and 128k C3 micro F1,
C3 false flags on clean contracts, C6 false accusations), writes E1/report.json, E1/report.md and
E1/predictions/{mini-rlm-s17-e1-base,mini-m1-rlm-s17-e1}-core.jsonl, and prints the gate verdict.
"""
import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

WORK = Path("C:/proj/halo-competition/halo-private-work")
sys.path.insert(0, str(WORK / "eval"))
from halo_eval.paths import contracts_dir  # noqa: E402
from halo_eval.report import TASKS, core_answers, core_summary, lines  # noqa: E402

ARMS = {"base": "mini-rlm-s17-e1-base", "m1": "mini-m1-rlm-s17-e1"}


def tokens(run):
    db = sqlite3.connect(run / "ledger.sqlite")
    c = Counter()
    for role, answer in db.execute("select role, answer from calls where state='done'"):
        usage = (json.loads(gzip.decompress(answer)).get("usage") or {}) if answer else {}
        c["calls"] += 1
        c[f"calls_{role}"] += 1
        c["prompt"] += usage.get("prompt_tokens") or 0
        c["completion"] += usage.get("completion_tokens") or 0
        c["reasoning"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("e1", type=Path)
    args = ap.parse_args()
    root = WORK / "eval"
    folder = contracts_dir(root, "dev")
    catalog = [c for c in lines(folder / "catalog.jsonl") if c["target_tokens"] <= 131072]
    traces, completed = {}, {}
    for tag, arm in ARMS.items():
        rows = lines(args.e1 / tag / "traces.jsonl")
        traces[tag] = rows
        # rollout.py stores the decoded answer; core_answers decodes "raw" again, so hand it back as JSON text.
        completed[arm] = {r["id"]: {"raw": json.dumps(r["answer"], ensure_ascii=False)} for r in rows}
    evidence = core_answers(root, folder, catalog, list(ARMS.values()), completed, args.e1)
    report = {"split": "dev", "settings": json.loads((args.e1 / "base" / "meta.json").read_text()), "arms": {}}
    report["settings"].pop("tools", None)
    for tag, arm in ARMS.items():
        summary = core_summary(evidence[arm], catalog)
        rows = traces[tag]
        n = len(rows)
        status = Counter(r["status"] for r in rows)
        tok = tokens(args.e1 / tag)
        summary["run"] = {
            "traces": n, "status": dict(status), "final_rate": status["final"] / n,
            "turn_limit": status["turn_limit"], "mean_root_calls": sum(r["root_calls"] or 0 for r in rows) / n,
            "reader_calls": sum(r["reader_calls"] for r in rows), "console_errors": sum(r["console_errors"] for r in rows),
            "tokens_per_trace": {k: tok[k] / n for k in ("prompt", "completion", "reasoning")},
            "model_calls": dict(tok),
            "exact_pass_by_task": {t: sum(r["score"]["score"] == 1 for r in rows if r["task"] == t) /
                                   max(1, sum(r["task"] == t for r in rows)) for t in TASKS},
        }
        report["arms"][arm] = summary
    b, m = (report["arms"][ARMS[k]] for k in ("base", "m1"))
    c3b, c3m = b["by_task"]["C3"], m["by_task"]["C3"]
    checks = {
        "C3 headline beats base": (m["C3_headline"] or 0) > (b["C3_headline"] or 0),
        "C3 false flags do not increase": c3m["false_flags"] <= c3b["false_flags"],
        "C6 false accusations <= 1/27": m["by_task"]["C6"]["false_accusations"] <= 1,
        "fewer turn-limit stops": m["run"]["turn_limit"] < b["run"]["turn_limit"],
    }
    report["gate"] = {"checks": checks, "pass": all(checks.values())}
    (args.e1 / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")

    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}"

    out = ["# E1 dev gate: base Inkling-2-Mini vs M1 (t1 SFT checkpoint-120, folded)", "",
           "Dev split, 80 packages, 400 questions, the evaluation's RLM at 8k-window settings on vLLM nightly "
           "(1x H100), low effort, seed 17, temperature 0.6, top-p 0.95, one sample. Reader on the same model.", "",
           "| Metric | Base | M1 |", "| --- | ---: | ---: |"]
    for t in TASKS:
        out.append(f"| {t} mean score | {pct(b['by_task'][t]['mean_score'])} | {pct(m['by_task'][t]['mean_score'])} |")
        out.append(f"| {t} exact pass | {pct(b['run']['exact_pass_by_task'][t])} | {pct(m['run']['exact_pass_by_task'][t])} |")
    for t in ("R2", "C3"):
        out.append(f"| {t} micro F1 | {pct(b['by_task'][t]['micro_f1'])} | {pct(m['by_task'][t]['micro_f1'])} |")
    out += [f"| **C3 headline** (32k+128k micro F1) | {pct(b['C3_headline'])} | {pct(m['C3_headline'])} |",
            f"| C3 false flags (clean) | {c3b['false_flags']}/{c3b['clean']} | {c3m['false_flags']}/{c3m['clean']} |",
            f"| C6 false accusations (clean) | {b['by_task']['C6']['false_accusations']}/{b['by_task']['C6']['clean']} | "
            f"{m['by_task']['C6']['false_accusations']}/{m['by_task']['C6']['clean']} |",
            f"| FINAL rate | {pct(b['run']['final_rate'])} | {pct(m['run']['final_rate'])} |",
            f"| Turn-limit stops | {b['run']['turn_limit']} | {m['run']['turn_limit']} |",
            f"| Status | {b['run']['status']} | {m['run']['status']} |",
            f"| Mean root calls | {b['run']['mean_root_calls']:.2f} | {m['run']['mean_root_calls']:.2f} |",
            f"| Reader calls | {b['run']['reader_calls']} | {m['run']['reader_calls']} |"]
    for k in ("prompt", "completion", "reasoning"):
        out.append(f"| {k} tokens / trace | {b['run']['tokens_per_trace'][k]:.0f} | {m['run']['tokens_per_trace'][k]:.0f} |")
    out += ["", "Cells by bin (R1 exact / R2 micro F1 / C1 exact / C3 micro F1 / C6 exact):", "",
            "| Arm | 8k | 32k | 128k |", "| --- | --- | --- | --- |"]
    for tag, arm in ARMS.items():
        s = report["arms"][arm]["by_bin"]
        cells = []
        for size in sorted(s, key=int):
            g = s[size]
            cells.append(" / ".join(pct(g[t]["micro_f1"] if t in ("R2", "C3") else g[t]["mean_score"]) for t in TASKS))
        out.append(f"| {tag} | " + " | ".join(cells) + " |")
    out += ["", "Gate: " + ("**PASS**" if report["gate"]["pass"] else "**FAIL**"), ""]
    out += [f"- {'yes' if v else 'no'}: {k}" for k, v in checks.items()]
    (args.e1 / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
