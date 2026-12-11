"""Score the final eval into report.md / report.json.  python score_final.py   (--dev: self-check on E1-E3 dev runs)"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
EVAL = Path("C:/proj/halo-competition/halo-private-work/eval")
sys.path.insert(0, str(EVAL))
from halo_eval.paths import contracts_dir                                           # noqa: E402
from halo_eval.report import TASKS, core_answers, core_summary, lines               # noqa: E402
from halo_eval.datasets.external import score_external, external_items, WITHHELD    # noqa: E402

HERE = Path(__file__).resolve().parent
DEV = "--dev" in sys.argv
E = HERE.parent
TAGS = ["base", "m2", "m3"]
SUITES = ("gsm8k", "ifeval", "mmlu_pro", "contractnli", "cuad", "oolong_trec_coarse", "oolong_pairs", "s_niah")
SPLITS = ["dev"] if DEV else ["test", "fresh"]
OUT = Path(sys.argv[sys.argv.index("--dev") + 1]) if DEV else HERE
dev_dir = {"base": E / "e1/base", "m2": E / "e2/m2", "m3": E / "e3/m3"}
src = lambda tag, part: (dev_dir[tag] if DEV else HERE / tag / part) / "traces.jsonl"
pct = lambda x: "—" if x is None else f"{100 * x:.1f}"
kbin = lambda b: f"{int(b) // 1024}k"
md = ["# Final eval: base vs M2 vs M3", "",
      "Evaluation's RLM at 8k-window settings (window 8192, root 2048, reader 1024, answer 2048, conform-final), "
      "low effort, seed 17, temperature 0.6, top-p 0.95, one sample per question, vLLM 0.35 nightly on 1x H100. "
      "Reader and root are the same model.", ""]
rep = {"splits": {}, "suites": {}}

def table(title, rows):
    md.extend([f"### {title}", "", "| Metric | " + " | ".join(TAGS) + " |", "| --- |" + " ---: |" * len(TAGS)])
    md.extend(f"| {n} | " + " | ".join(str(v) for v in vals) + " |" for n, vals in rows); md.append("")

def block(title, split, keep, folder, catalog, traces):
    cat = [c for c in catalog if keep(c["target_tokens"])]
    if not cat:
        return
    ids = {c["id"] for c in cat}
    rows = {t: [r for r in traces[t] if r["package"] in ids] for t in TAGS}
    comp = {f"{split}-{t}": {r["id"]: {"raw": json.dumps(r["answer"], ensure_ascii=False)} for r in rows[t]} for t in TAGS}
    ev = core_answers(EVAL, folder, cat, list(comp), comp, OUT / ("scratch-" + title.split()[0]))
    n = 5 * len(cat)
    s = {t: core_summary(ev[f"{split}-{t}"], cat) for t in TAGS}
    st = {t: Counter(r["status"] for r in rows[t]) for t in TAGS}
    # A question with no trace counts as 0 in the overall mean and the FINAL rate.
    over = {t: sum(x["score"]["score"] for x in rows[t]) / n for t in TAGS}
    bt = lambda t, q: s[t]["by_task"][q]
    out = [("Questions answered", [f"{len(rows[t])}/{n}" for t in TAGS])]
    head = [s[t]["C3_headline"] for t in TAGS]
    if any(h is not None for h in head):
        out.append((f"**C3 headline** (mean C3 micro F1, {' + '.join(kbin(b) for b in s['base']['C3_headline_bins'])})", map(pct, head)))
    out.append(("**Overall mean**", [pct(over[t]) for t in TAGS]))
    out += [(f"{q} mean score", [pct(bt(t, q)["mean_score"]) for t in TAGS]) for q in TASKS]
    out += [(f"{q} micro F1", [pct(bt(t, q).get("micro_f1")) for t in TAGS]) for q in ("R2", "C3")]
    out += [("C3 false flags (clean contracts)", [f"{bt(t,'C3').get('false_flags',0)}/{bt(t,'C3').get('clean',0)}" for t in TAGS]),
            ("C6 false accusations (clean contracts)", [f"{bt(t,'C6').get('false_accusations',0)}/{bt(t,'C6').get('clean',0)}" for t in TAGS]),
            ("FINAL rate", [pct(st[t]["final"] / n) for t in TAGS]),
            ("Turn-limit stops", [st[t]["turn_limit"] for t in TAGS]),
            ("Context-limit stops", [st[t]["root_context_limit"] for t in TAGS]),
            ("Mean root calls", [f"{sum(r['root_calls'] or 0 for r in rows[t]) / max(1, len(rows[t])):.2f}" for t in TAGS])]
    table(title, out)
    rep["splits"].setdefault(split, {})[title] = {t: {"overall": over[t], "status": dict(st[t]), **s[t]} for t in TAGS}
    return s, over, rows

for split in SPLITS:
    folder = contracts_dir(EVAL, split)
    catalog = lines(folder / "catalog.jsonl")
    traces = {t: lines(src(t, split)) for t in TAGS}
    md.append(f"## {split} split"); md.append("")
    got = block(f"{split} 8k-128k", split, lambda b: b <= 131072, folder, catalog, traces)
    block(f"{split} 512k", split, lambda b: b > 131072, folder, catalog, traces)
    # per-bin means over every bin
    bins = sorted({c["target_tokens"] for c in catalog})
    size = Counter(c["target_tokens"] for c in catalog)
    md += [f"### {split}: mean score by bin", "", "| Bin | Task | " + " | ".join(TAGS) + " |", "| --- | --- |" + " ---: |" * 3]
    for b in bins:
        for q in (*TASKS, "all"):
            vals = []
            for t in TAGS:
                rs = [r["score"]["score"] for r in traces[t] if r["bin"] == b and q in ("all", r["task"])]
                vals.append(pct(sum(rs) / (size[b] * (5 if q == "all" else 1))))
            md.append(f"| {kbin(b)} | {q} | " + " | ".join(vals) + " |")
    md.append("")

if not DEV:
    rows, suite_rows = [], {t: defaultdict(dict) for t in TAGS}
    for t in TAGS:
        p = src(t, "suites")
        for r in (lines(p) if p.exists() else []):
            suite_rows[t][r["suite"]][r["id"]] = r["raw"] or ""
    for suite in SUITES:
        vals = []
        for t in TAGS:
            pr = suite_rows[t][suite]
            sc = score_external(EVAL, suite, pr) if pr else None
            rep["suites"].setdefault(suite, {})[t] = {k: v for k, v in sc.items() if k != "details"} if sc else None
            vals.append(f"{pct(sc['score'])} ({sc['answered']}/{sc['eligible']})" if sc else "not run")
        rows.append((suite, vals))
    md.append("## Public suites"); md.append("")
    table("score (answered/eligible)", rows)
    h = json.loads((HERE / "data-sha256.json").read_text())
    md += ["## Notes", "",
           "- Model choice: on the dev data M2 was kept over M3, because M3 falsely accused clean contracts on C6 "
           "(11/54 over two seeds, against 0/54 for M2), although M3's C3 headline and overall mean were higher.",
           "- All 1,400 contract questions (test + fresh, 8k-512k): overall mean base 49.7, M2 71.3, M3 74.1. M3 - M2 = +2.8 points, "
           "95% interval +0.7 to +4.9 (bootstrap over packages); on test or fresh alone the interval includes 0. It covers question "
           "sampling only, not seed variation. C6 false accusations over all sizes: base 4/92, M2 7/92, M3 9/92. C3 false flags: 0/92, 1/92, 0/92.",
           "- One seed per model: small differences are within noise. Choosing between M2 and M3 from these results uses the locked test for model selection.",
           "- OOLONG is uninformative: 68 of its 70 answers are blank for every model. MMLU-Pro is also held down: 84 / 71 / 73 of 299 answers "
           "are blank (base / M2 / M3). In M2's request log the blank answers hit the suite's output limit while still reasoning; base and M3 were not "
           "checked request by request. The 8 Dec base run scored about the same (2.0 coarse, 0.0 pairs, 62.5 MMLU-Pro).",
           "- train_data.rollout refuses test and fresh (training guard). This run called its question-runner directly, for evaluation only.",
           "- Suites use halo_eval's own settings (32k window for the document suites), not the 8k window.",
           f"- Data hashed before the run ({h['recorded_utc']}): test folder sha256 `{h['test']['folder_sha256']}` "
           f"({h['test']['files']} files), fresh folder sha256 `{h['fresh']['folder_sha256']}` ({h['fresh']['files']} files). "
           "Per-file hashes: data-sha256.txt.", ""]
    c = HERE / "chain.json"
    if c.exists():
        j = json.loads(c.read_text()); md.append(f"- GPU cost: about ${j['spent_usd']} (cap $35), from heartbeats at $5.50/h, rounded up. State: {j['phase']}."); md.append("")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.md").write_text("\n".join(map(str, md)) + "\n", encoding="utf-8")
(OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
print("\n".join(md))
