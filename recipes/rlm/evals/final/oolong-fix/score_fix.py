"""Before/after scores. Before = final eval answers. After = OOLONG rerun, and MMLU-Pro with its blank items replaced."""
import json, sys
E = "C:/proj/halo-competition/halo-private-work/eval"; sys.path.insert(0, E)
from halo_eval.scoring.external import score_suite
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
out = {}
for m in ("base", "m2", "m3"):
    old = load(f"../{m}/suites/traces.jsonl"); new = load(f"{m}/answers.jsonl")
    for s in ("oolong_trec_coarse", "oolong_pairs", "mmlu_pro"):
        b = {r["id"]: r["raw"] for r in old if r["suite"] == s}
        n = [r for r in new if r["suite"] == s]
        fill = {**(b if s == "mmlu_pro" else {}), **{r["id"]: r["raw"] for r in n}}
        out[f"{m}/{s}"] = {"before": 100 * score_suite(E, s, b)["score"], "after": 100 * score_suite(E, s, fill)["score"],
            "blank_before": sum(not v.strip() for v in b.values()), "blank_after": sum(not v.strip() for v in fill.values()),
            "n_after": len(fill), "forced": sum(r["forced"] for r in n), "rerun": len(n),
            "max_total": max((r["prompt_tokens"] + r["step1_tokens"] + (r["answer_tokens"] or 0) for r in n), default=0)}
        print(f"{m}/{s}", out[f"{m}/{s}"])
json.dump(out, open("scores.json", "w"), indent=1)
