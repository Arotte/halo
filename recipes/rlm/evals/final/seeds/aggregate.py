"""Seeds 17, 18 and 19 of the final contract eval, base and M3: per seed and mean +- spread.

    python aggregate.py          (after: modal volume get halo-runs /evals/final/seeds/s18 s18, same for s19)

Scores every run with recipes/rlm/score_local.py (the same numbers score_final.py gives) and writes seeds.md and
seeds.json here.
"""
import json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "C:/proj/halo-private/recipes/rlm")
from score_local import score_run      # noqa: E402

RUNS = {17: HERE.parent, 18: HERE / "s18", 19: HERE / "s19"}
TAGS = {"base": "Base", "m3": "M3"}


def metrics(rep):
    sp = rep["splits"]
    blocks = [b for s in sp.values() for b in s["blocks"].values()]
    ff = [sum(b["C3_false_flags"][i] for b in blocks) for i in (0, 1)]
    fa = [sum(b["C6_false_accusations"][i] for b in blocks) for i in (0, 1)]
    return {
        "All 1,400 questions, overall mean": 100 * rep["overall"],
        "Test 8k-128k (600 q), overall mean": 100 * sp["test"]["blocks"]["8k-128k"]["overall"],
        "Test 512k (200 q), overall mean": 100 * sp["test"]["blocks"]["512k"]["overall"],
        "Fresh 8k-128k (450 q), overall mean": 100 * sp["fresh"]["blocks"]["8k-128k"]["overall"],
        "Fresh 512k (150 q), overall mean": 100 * sp["fresh"]["blocks"]["512k"]["overall"],
        "Test Find risks (C3) headline F1 (32k+128k)": 100 * sp["test"]["blocks"]["8k-128k"]["C3_headline"],
        "Fresh Find risks (C3) headline F1 (32k+128k)": 100 * sp["fresh"]["blocks"]["8k-128k"]["C3_headline"],
        "Find risks (C3) false flags, clean contracts (of 92)": ff[0],
        "Compare documents (C6) false accusations, clean contracts (of 92)": fa[0],
        "FINAL rate (%)": 100 * sum(b["final"] for b in blocks) / sum(b["questions"] for b in blocks),
        "_clean": (ff[1], fa[1]),
    }


res = {}
for seed, root in RUNS.items():
    for tag in TAGS:
        d = root / tag
        rep = score_run(d, scratch=HERE / "scratch" / f"s{seed}-{tag}")
        assert rep["questions"] == 1400, (seed, tag, rep["questions"])
        res.setdefault(tag, {})[seed] = metrics(rep)
        assert res[tag][seed].pop("_clean") == (92, 92)

names = list(next(iter(res["base"].values())))
fmt = lambda x: f"{x:.1f}" if isinstance(x, float) else str(x)
md = ["# Final contract eval over three seeds: base vs M3", "",
      "Locked test + fresh splits, 1,400 questions each run, 8k-512k. Same settings for every run: the evaluation's RLM "
      "at the 8k-window settings, low effort, temperature 0.6, top-p 0.95, one sample per question, vLLM 0.35.0 on 1x H100. "
      "Only the request seed changes (seed x 1000). Seed 17 is the original final eval (../report.md).", "",
      "| Metric | " + " | ".join(f"{TAGS[t]} s{s}" for t in TAGS for s in RUNS) + " | Base mean ± sd | M3 mean ± sd |",
      "| --- |" + " ---: |" * (2 * len(RUNS) + 2)]
summary = {}
for n in names:
    cells = [fmt(res[t][s][n]) for t in TAGS for s in RUNS]
    ms = []
    for t in TAGS:
        v = [res[t][s][n] for s in RUNS]
        m, sd = statistics.mean(v), statistics.stdev(v)
        summary.setdefault(t, {})[n] = {"mean": m, "sd": sd, "min": min(v), "max": max(v), "seeds": v}
        ms.append(f"{m:.1f} ± {sd:.1f}")
    md.append(f"| {n} | " + " | ".join(cells) + " | " + " | ".join(ms) + " |")
md += ["", "sd is the sample standard deviation over the three seeds."]
(HERE / "seeds.md").write_text("\n".join(md) + "\n", encoding="utf-8")
(HERE / "seeds.json").write_text(json.dumps({"per_seed": res, "summary": summary}, indent=1))
print("\n".join(md))
