"""Score the E3 dev gate: M3 (GRPO round 2, folded into M2) against E2's M2 and E1's M1 and base, same settings.

    python recipes/rlm/score_e3.py C:/proj/halo-workdir/evals/e3 --e2 C:/proj/halo-workdir/evals/e2 --e1 C:/proj/halo-workdir/evals/e1

Reads E3/m3, E2/m2 and E1/{base,m1} (traces.jsonl, ledger.sqlite) and scores all four with halo_eval's report code.
Writes E3/report.json, E3/report.md and E3/predictions/*-core.jsonl. Keep rule: M3 is kept only if its C3 headline and
its overall mean (over all dev questions) beat M2's, with no more C3 false flags and no more C6 false accusations.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from score_e1 import TASKS, WORK, contracts_dir, core_answers, core_summary, lines, tokens

ARMS = {"base": "mini-rlm-s17-e1-base", "m1": "mini-m1-rlm-s17-e1", "m2": "mini-m2-rlm-s17-e2",
        "m3": "mini-m3-rlm-s17-e3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("e3", type=Path)
    ap.add_argument("--e2", type=Path, required=True)
    ap.add_argument("--e1", type=Path, required=True)
    args = ap.parse_args()
    dirs = {"base": args.e1 / "base", "m1": args.e1 / "m1", "m2": args.e2 / "m2",
            "m3": args.e3 / "m3"}
    root = WORK / "eval"
    folder = contracts_dir(root, "dev")
    catalog = [c for c in lines(folder / "catalog.jsonl") if c["target_tokens"] <= 131072]
    traces, completed = {}, {}
    for tag, arm in ARMS.items():
        rows = lines(dirs[tag] / "traces.jsonl")
        traces[tag] = rows
        completed[arm] = {r["id"]: {"raw": json.dumps(r["answer"], ensure_ascii=False)} for r in rows}
    evidence = core_answers(root, folder, catalog, list(ARMS.values()), completed, args.e3)
    report = {"split": "dev", "settings": json.loads((dirs["m3"] / "meta.json").read_text()), "arms": {}}
    report["settings"].pop("tools", None)
    for tag, arm in ARMS.items():
        summary = core_summary(evidence[arm], catalog)
        rows = traces[tag]
        n = len(rows)
        status = Counter(r["status"] for r in rows)
        tok = tokens(dirs[tag])
        summary["overall_mean"] = sum(r["score"]["score"] for r in rows) / n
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
    b, m1, m2, m3 = (report["arms"][ARMS[k]] for k in ("base", "m1", "m2", "m3"))
    checks = {
        "C3 headline beats M2": (m3["C3_headline"] or 0) > (m2["C3_headline"] or 0),
        "overall mean beats M2": m3["overall_mean"] > m2["overall_mean"],
        "C3 false flags not above M2": m3["by_task"]["C3"]["false_flags"] <= m2["by_task"]["C3"]["false_flags"],
        "C6 false accusations not above M2":
            m3["by_task"]["C6"]["false_accusations"] <= m2["by_task"]["C6"]["false_accusations"],
    }
    report["keep"] = {"checks": checks, "keep_m3": all(checks.values())}
    (args.e3 / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")

    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}"

    def row(label, f):
        return f"| {label} | " + " | ".join(f(a) for a in (b, m1, m2, m3)) + " |"

    out = ["# E3 dev gate: M3 (GRPO round 2 over M2) vs M2, M1 and base", "",
           "Dev split, 80 packages, 400 questions, the evaluation's RLM at 8k-window settings on vLLM nightly "
           "(1x H100), low effort, seed 17, temperature 0.6, top-p 0.95, one sample. Reader on the same model. "
           "Base and M1 are E1's runs, M2 is E2's.", "",
           "| Metric | Base | M1 | M2 | M3 |", "| --- | ---: | ---: | ---: | ---: |"]
    for t in TASKS:
        out.append(row(f"{t} mean score", lambda a, t=t: pct(a["by_task"][t]["mean_score"])))
        out.append(row(f"{t} exact pass", lambda a, t=t: pct(a["run"]["exact_pass_by_task"][t])))
    for t in ("R2", "C3"):
        out.append(row(f"{t} micro F1", lambda a, t=t: pct(a["by_task"][t]["micro_f1"])))
    out += [row("**C3 headline** (32k+128k micro F1)", lambda a: pct(a["C3_headline"])),
            row("**Overall mean** (all 400)", lambda a: pct(a["overall_mean"])),
            row("C3 false flags (clean)", lambda a: f"{a['by_task']['C3']['false_flags']}/{a['by_task']['C3']['clean']}"),
            row("C6 false accusations (clean)",
                lambda a: f"{a['by_task']['C6']['false_accusations']}/{a['by_task']['C6']['clean']}"),
            row("FINAL rate", lambda a: pct(a["run"]["final_rate"])),
            row("Turn-limit stops", lambda a: str(a["run"]["turn_limit"])),
            row("Status", lambda a: str(a["run"]["status"])),
            row("Mean root calls", lambda a: f"{a['run']['mean_root_calls']:.2f}"),
            row("Console errors", lambda a: str(a["run"]["console_errors"]))]
    for k in ("prompt", "completion", "reasoning"):
        out.append(row(f"{k} tokens / trace", lambda a, k=k: f"{a['run']['tokens_per_trace'][k]:.0f}"))
    out += ["", "Cells by bin (R1 exact / R2 micro F1 / C1 exact / C3 micro F1 / C6 exact):", "",
            "| Arm | 8k | 32k | 128k |", "| --- | --- | --- | --- |"]
    for tag, arm in ARMS.items():
        s = report["arms"][arm]["by_bin"]
        cells = []
        for size in sorted(s, key=int):
            g = s[size]
            cells.append(" / ".join(pct(g[t]["micro_f1"] if t in ("R2", "C3") else g[t]["mean_score"]) for t in TASKS))
        out.append(f"| {tag} | " + " | ".join(cells) + " |")
    out += ["", "Keep M3: " + ("**YES**" if report["keep"]["keep_m3"] else "**NO**"), ""]
    out += [f"- {'yes' if v else 'no'}: {k}" for k, v in checks.items()]
    (args.e3 / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
