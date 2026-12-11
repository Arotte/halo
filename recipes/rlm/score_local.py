"""Score one model's contract run, the way evals/final/score_final.py scores the final eval.

    python recipes/rlm/score_local.py RUN_DIR [--json OUT.json]

RUN_DIR holds one folder per split (test, fresh or dev), each with the traces.jsonl, meta.json and total.txt that
evals/final/final_driver.py writes. Prints, for each split and size block (8k-128k, 512k): the overall mean, the
mean score of each task, the Find risks (C3) headline (mean C3 micro F1 over the 32k and 128k bins), Find risks (C3)
false flags and Compare documents (C6) false accusations on clean contracts, and the FINAL rate; then the mean score
by bin, and the overall mean over every question run.

A full split counts a question with no trace as 0, as score_final.py does. A run with --limit counts only the
questions it ran.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

RLM = Path(__file__).resolve().parent
EVAL = RLM / "eval"
sys.path.insert(0, str(EVAL))
from halo_eval.paths import contracts_dir                                # noqa: E402
from halo_eval.report import TASKS, core_answers, core_summary, lines    # noqa: E402

NAMES = {"R1": "Find a term (R1)", "R2": "Find all fees (R2)", "C1": "Answer or abstain (C1)",
         "C3": "Find risks (C3)", "C6": "Compare documents (C6)"}
pct = lambda x: "-" if x is None else f"{100 * x:.1f}"
kbin = lambda b: f"{int(b) // 1024}k"


def block(split, keep, folder, catalog, traces, full, scratch):
    cat = [c for c in catalog if keep(c["target_tokens"])]
    ids = {c["id"] for c in cat}
    rows = [r for r in traces if r["package"] in ids]
    if not cat or not rows:
        return None
    comp = {"m": {r["id"]: {"raw": json.dumps(r["answer"], ensure_ascii=False)} for r in rows}}
    ev = core_answers(EVAL, folder, cat, ["m"], comp, scratch)
    s = core_summary(ev["m"], cat)
    n = 5 * len(cat) if full else len(rows)
    st = Counter(r["status"] for r in rows)
    c3, c6 = s["by_task"]["C3"], s["by_task"]["C6"]
    return {"questions": n, "answered": len(rows),
            "overall": sum(r["score"]["score"] for r in rows) / n,
            "score_sum": sum(r["score"]["score"] for r in rows),
            "tasks": {q: s["by_task"][q]["mean_score"] for q in TASKS},
            "C3_headline": s["C3_headline"] if full else None,
            "C3_headline_bins": [kbin(b) for b in s["C3_headline_bins"]],
            "C3_false_flags": [c3.get("false_flags", 0), c3.get("clean", 0)],
            "C6_false_accusations": [c6.get("false_accusations", 0), c6.get("clean", 0)],
            "final": st["final"], "final_rate": st["final"] / n, "status": dict(st)}


def score_run(run, scratch=None):
    run = Path(run)
    out = {"splits": {}}
    tot_sum = tot_n = 0
    for split_dir in sorted(p for p in run.iterdir() if p.name in ("dev", "fresh", "test") and (p / "traces.jsonl").exists()):
        split = split_dir.name
        folder = contracts_dir(EVAL, split)
        catalog = lines(folder / "catalog.jsonl")
        traces = lines(split_dir / "traces.jsonl")
        total = int((split_dir / "total.txt").read_text()) if (split_dir / "total.txt").exists() else len(traces)
        full = total == 5 * len(catalog)
        sc = Path(scratch or split_dir / "scratch")
        res = {"full": full, "questions": total if full else len(traces), "blocks": {}, "bins": {}}
        for name, keep in (("8k-128k", lambda b: b <= 131072), ("512k", lambda b: b > 131072)):
            b = block(split, keep, folder, catalog, traces, full, sc / name)
            if b:
                res["blocks"][name] = b
        size = Counter(c["target_tokens"] for c in catalog)
        for b in sorted(size):
            rs = [r for r in traces if r["bin"] == b]
            den = 5 * size[b] if full else len(rs)
            if den and rs:
                per = {q: [r["score"]["score"] for r in rs if r["task"] == q] for q in TASKS}
                res["bins"][kbin(b)] = {q: (sum(per[q]) / size[b] if full else
                                            (sum(per[q]) / len(per[q]) if per[q] else None)) for q in TASKS}
                res["bins"][kbin(b)]["all"] = sum(r["score"]["score"] for r in rs) / den
        s_sum = sum(b["score_sum"] for b in res["blocks"].values())
        res["overall"] = s_sum / res["questions"]
        tot_sum += s_sum; tot_n += res["questions"]
        out["splits"][split] = res
    out["overall"] = tot_sum / tot_n if tot_n else None
    out["questions"] = tot_n
    return out


def show(rep):
    for split, res in rep["splits"].items():
        print(f"\n== {split} ({res['questions']} questions{'' if res['full'] else ', sample run'}) "
              f"overall mean {pct(res['overall'])}")
        for name, b in res["blocks"].items():
            print(f"  {split} {name}: overall mean {pct(b['overall'])} ({b['answered']}/{b['questions']} answered)")
            for q in TASKS:
                print(f"    {NAMES[q]:<28} mean score {pct(b['tasks'][q])}")
            if b["C3_headline"] is not None:
                print(f"    Find risks (C3) headline ({'+'.join(b['C3_headline_bins'])} micro F1): {pct(b['C3_headline'])}")
            print(f"    Find risks (C3) false flags on clean contracts: {b['C3_false_flags'][0]}/{b['C3_false_flags'][1]}")
            print(f"    Compare documents (C6) false accusations on clean contracts: "
                  f"{b['C6_false_accusations'][0]}/{b['C6_false_accusations'][1]}")
            print(f"    FINAL rate: {pct(b['final_rate'])}   statuses: {b['status']}")
        print(f"  {split}: mean score by bin")
        for k, v in res["bins"].items():
            print(f"    {k:>5}: all {pct(v['all'])}  " + "  ".join(f"{q} {pct(v[q])}" for q in TASKS))
    print(f"\nOVERALL MEAN over {rep['questions']} questions: {pct(rep['overall'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--json")
    a = ap.parse_args()
    rep = score_run(a.run)
    show(rep)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
