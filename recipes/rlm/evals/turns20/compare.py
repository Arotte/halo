"""Base and M3 at a 10- vs 20-turn root cap, seed 17, test + fresh (1,400 questions). Writes report.md and report.json.

    modal volume get --force halo-runs /evals/turns20/s17 s17
    python compare.py

10-turn runs are the original final eval (../final/{base,m3}); 20-turn runs are s17/{base,m3}. Scores are the
per-question scores in each trace (they reproduce the final eval's 49.7 / 74.1). A missing trace counts as 0.
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {"Base@10": HERE.parent / "final/base", "Base@20": HERE / "s17/base",
        "M3@10": HERE.parent / "final/m3", "M3@20": HERE / "s17/m3"}
PARTS = ("test", "fresh")


def load(d):
    out = {}
    for p in PARTS:
        f = d / p / "traces.jsonl"
        if f.exists():
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    out[r["id"]] = {"score": r["score"]["score"], "status": r["status"], "calls": r["root_calls"] or 0,
                                    "bin": r["bin"], "task": r["task"], "part": p}
    return out


R = {k: load(v) for k, v in RUNS.items()}
ids = sorted(R["Base@10"])
assert len(ids) == 1400
missing = {k: len(set(ids) - set(v)) for k, v in R.items()}
sc = lambda run, q: R[run][q]["score"] if q in R[run] else 0.0
mean = lambda run, qs: 100 * sum(sc(run, q) for q in qs) / len(qs) if qs else float("nan")
st = lambda run, q: R[run][q]["status"] if q in R[run] else "missing"

md = ["# Turn cap 10 vs 20: base and M3, seed 17", "",
      "Locked test + fresh splits, 1,400 questions, 8k-512k. Identical to the final eval (8k window, root 2048, reader "
      "1024, answer 2048, low effort, temperature 0.6, top-p 0.95, seed 17, vLLM 0.35 on 1x H100) except the RLM root "
      "turn cap. 10-turn numbers are the original seed-17 final eval.", "",
      "Missing traces (scored 0): " + ", ".join(f"{k} {v}" for k, v in missing.items()), "",
      "## Overall", "", "| Run | Mean score | FINAL | Turn-limit stops | Context-limit stops | Other | Mean root calls |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
rep = {"missing": missing, "overall": {}, "by_base10_status": {}, "by_own_status": {}}
for k in RUNS:
    c = Counter(st(k, q) for q in ids)
    calls = sum(R[k][q]["calls"] for q in ids if q in R[k]) / max(1, len(R[k]))
    rep["overall"][k] = {"mean": mean(k, ids), "status": dict(c), "mean_root_calls": calls}
    other = len(ids) - c["final"] - c["turn_limit"] - c["root_context_limit"]
    md.append(f"| {k} | {mean(k, ids):.1f} | {c['final']} | {c['turn_limit']} | {c['root_context_limit']} | {other} | {calls:.2f} |")

# Split by what base did at 10 turns: the questions where the 10-turn cap bit base, and the rest.
groups = {"Base@10 reached FINAL": [q for q in ids if st("Base@10", q) == "final"],
          "Base@10 hit the turn cap": [q for q in ids if st("Base@10", q) == "turn_limit"],
          "Base@10 other stop (context limit etc.)": [q for q in ids if st("Base@10", q) not in ("final", "turn_limit")]}
md += ["", "## Split by how base ended at 10 turns", "",
       "| Questions | n | " + " | ".join(RUNS) + " | M3@10 − Base@10 | M3@10 − Base@20 |",
       "| --- | ---: |" + " ---: |" * (len(RUNS) + 2)]
for g, qs in groups.items():
    m = {k: mean(k, qs) for k in RUNS}
    rep["by_base10_status"][g] = {"n": len(qs), **m}
    md.append(f"| {g} | {len(qs)} | " + " | ".join(f"{m[k]:.1f}" for k in RUNS)
              + f" | {m['M3@10'] - m['Base@10']:+.1f} | {m['M3@10'] - m['Base@20']:+.1f} |")
# Contribution of each group to the overall gap (points of the 1,400-question mean).
md += ["", "Contribution to the overall gap (points of the 1,400-question mean):", "",
       "| Questions | M3@10 − Base@10 | M3@10 − Base@20 | M3@20 − Base@20 |", "| --- | ---: | ---: | ---: |"]
for g, qs in groups.items():
    d = lambda a, b: 100 * sum(sc(a, q) - sc(b, q) for q in qs) / len(ids)
    md.append(f"| {g} | {d('M3@10', 'Base@10'):+.1f} | {d('M3@10', 'Base@20'):+.1f} | {d('M3@20', 'Base@20'):+.1f} |")

# What happened to base's capped questions when given 20 turns.
capped = groups["Base@10 hit the turn cap"]
c20 = Counter(st("Base@20", q) for q in capped)
md += ["", f"Base@10's {len(capped)} capped questions, at 20 turns: "
       + ", ".join(f"{v} {k}" for k, v in c20.most_common())
       + f"; mean score there {mean('Base@20', [q for q in capped if st('Base@20', q) == 'final']):.1f} when it now reaches FINAL."]
rep["base10_capped_at_20"] = dict(c20)

# Both models reach FINAL (each at its own cap).
md += ["", "## Questions where both runs reached FINAL", "", "| Pair | n | first | second | diff |", "| --- | ---: | ---: | ---: | ---: |"]
for a, b in (("M3@10", "Base@10"), ("M3@10", "Base@20"), ("M3@20", "Base@20")):
    qs = [q for q in ids if st(a, q) == "final" and st(b, q) == "final"]
    rep.setdefault("both_final", {})[f"{a} vs {b}"] = {"n": len(qs), a: mean(a, qs), b: mean(b, qs)}
    md.append(f"| {a} vs {b} | {len(qs)} | {mean(a, qs):.1f} | {mean(b, qs):.1f} | {mean(a, qs) - mean(b, qs):+.1f} |")

# By split / bin, overall mean.
md += ["", "## By split and length", "", "| Block | n | " + " | ".join(RUNS) + " |", "| --- | ---: |" + " ---: |" * len(RUNS)]
for p in PARTS:
    for name, keep in (("8k-128k", lambda b: b < 512 * 1024), ("512k", lambda b: b >= 512 * 1024)):
        qs = [q for q in ids if R["Base@10"][q]["part"] == p and keep(R["Base@10"][q]["bin"])]
        md.append(f"| {p} {name} | {len(qs)} | " + " | ".join(f"{mean(k, qs):.1f}" for k in RUNS) + " |")

(HERE / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
(HERE / "report.json").write_text(json.dumps(rep, indent=1))
print("\n".join(md))
