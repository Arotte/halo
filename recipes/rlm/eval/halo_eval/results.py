"""Build runs/RESULTS.md and runs/results-heatmap.svg from the saved runs.

Reads each run's report.json and predictions/*-core.jsonl, rescores every saved
answer with the contract scorer, once as submitted and once with the number-format
fix (agent/conform.py) applied, and checks the as-submitted scores against
report.json. Makes no model calls and needs no ledger.

    python -m halo_eval.results            # from eval/
    python -m halo_eval.results --check    # rebuild in memory, fail if the files differ
"""

import argparse
import gzip
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

from .agent.conform import conform
from .paths import contracts_dir
from .report import write_atomic
from .scoring import contracts as scorer

EVAL = Path(__file__).resolve().parents[1]
RUNS = EVAL.parent / "runs"
TASKS = ["R1", "R2", "C1", "C3", "C6"]
BINS = [8192, 32768, 131072]
BIN_LABEL = {8192: "8k", 32768: "32k", 131072: "128k"}
METRIC = {"R1": "exact", "R2": "mean F1", "C1": "exact", "C3": "micro F1", "C6": "exact"}

# One row per scored method. "group" decides the section; "limit_ok" marks methods
# that keep every request inside the 32k window (the competition rule).
ARMS = [
    # 8 Dec base comparison: locked test split, original harness.
    dict(run="base-comparison-2026-12-08", arm="mini-direct-s17", group="base",
         model="Mini", method="Direct, full context (M0)", window="none", limit_ok=False,
         changes="Original harness: 1024/2048 answer limits, so 373 of 870 direct answers came back empty."),
    dict(run="base-comparison-2026-12-08", arm="mini-fixed-s17", group="base",
         model="Mini", method="Fixed 8k chunks (B1)", window="32k", limit_ok=True,
         changes="Readers capped at 384 tokens incl. reasoning: 2,406 of 4,531 hit the cap."),
    dict(run="base-comparison-2026-12-08", arm="mini-rlm-s17", group="base",
         model="Mini", method="RLM, 32k window", window="32k", limit_ok=True,
         changes="Original console: 288 of 400 console items hit the 10-turn limit, 0 reader calls."),
    dict(run="base-comparison-2026-12-08", arm="frontier-direct-s17", group="base",
         model="Gemini 2.5 Flash-Lite", method="Direct, full context (M0)", window="none", limit_ok=False,
         changes="Quotes often cited the wrong document ID."),
    dict(run="base-comparison-2026-12-08", arm="frontier-fixed-s17", group="base",
         model="Gemini 2.5 Flash-Lite", method="Fixed 8k chunks (B1)", window="32k", limit_ok=True, changes=""),
    dict(run="base-comparison-2026-12-08", arm="frontier-rlm-s17", group="base",
         model="Gemini 2.5 Flash-Lite", method="RLM, 32k window", window="32k", limit_ok=True, changes=""),
    # 8-9 Dec dev reruns: dev split, fixed harness (PR 1) and later changes.
    dict(run="dev-fix-2026-12-08", arm="mini-direct-s17-dev-fix1", group="dev",
         model="Mini", method="Direct, full context (M0)", window="none", limit_ok=False,
         changes="PR 1: answer limit 4096 (empty answers 27/400). Reads past 32k, so it is a reference only."),
    dict(run="dev-fix-2026-12-08", arm="mini-truncated-s17-dev-fix1", group="dev",
         model="Mini", method="Cut to 32k (M0c)", window="32k", limit_ok=True,
         changes="PR 1: new baseline, keeps the start of the package that fits 32k."),
    dict(run="dev-fix-2026-12-08", arm="mini-rlm-s17-dev-fix1", group="dev", superseded=True,
         model="Mini", method="RLM, 32k window, old console", window="32k", limit_ok=True,
         changes="PR 1 harness, console before PR 3. 175 of 265 long items hit the turn limit. Superseded by the next row."),
    dict(run="dev-fix-2026-12-08", arm="mini-rlm-s17-dev-fix2", group="dev",
         model="Mini", method="RLM, 32k window", window="32k", limit_ok=True,
         changes="PR 3 console fixes (results in PR 5): turn-limit stops 175 to 78."),
    dict(run="dev-fix-2026-12-08", arm="mini-rlm-s17-dev-w8k", group="dev",
         model="Mini", method="RLM, 8k window", window="8k", limit_ok=True,
         changes="PR 6 window option and --conform-final (results in PR 7). Every item goes through the RLM, including 8k packages."),
    dict(run="dev-fix-2026-12-08", arm="mini-truncated-s17-dev-w8k", group="dev",
         model="Mini", method="Cut to 8k", window="8k", limit_ok=True,
         changes="PR 7: the 8k-window counterpart of M0c."),
]


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


_SPLITS = {}


def split_data(split):
    """Catalog bin, gold, documents and response schema for every package of a split."""
    if split not in _SPLITS:
        folder = contracts_dir(EVAL, split)
        gold = {g["id"]: g for g in _lines(folder / "private" / "gold.jsonl")}
        packages = {}
        for row in _lines(folder / "catalog.jsonl"):
            if row["target_tokens"] not in BINS:
                continue
            with gzip.open(folder / row["path"], "rt", encoding="utf-8") as f:
                pkg = json.load(f)
            packages[row["id"]] = dict(
                bin=row["target_tokens"],
                gold=gold[row["id"]],
                docs={d["document_id"]: d["text"] for d in pkg["documents"]},
                schema={q["task"]: q["response_schema"] for q in pkg["questions"]},
            )
        _SPLITS[split] = packages
    return _SPLITS[split]


def score_arm(path, packages, fix):
    """Per-bin cells {bin: {task: value}} plus flags, scoring each saved answer."""
    cells = {(b, t): Counter() for b in BINS for t in TASKS}
    changed = Counter()
    for row in _lines(path):
        pkg = packages[row["id"]]
        task, pred = row["task"], row["answer"]
        if fix:
            events = []
            pred = conform(pred, pkg["schema"][task], events)
            changed[task] += bool(events)
        s = scorer.score(task, pred, pkg["gold"]["answers"][task], pkg["docs"])
        c = cells[pkg["bin"], task]
        c.update(n=1, score=s["score"], tp=s["tp"], fp=s["fp"], fn=s["fn"])
        if task == "C3" and pkg["gold"]["clean_risks"]:
            c.update(clean=1, flagged=int(isinstance(pred, list) and bool(pred)))
        if task == "C6" and pkg["gold"]["clean_override"]:
            c.update(clean=1, flagged=int(isinstance(pred, dict) and pred.get("override_id") is not None))
    out = {}
    for b in BINS:
        out[b] = {}
        for t in TASKS:
            c = cells[b, t]
            if not c["n"]:
                out[b][t] = None
            elif t == "C3":
                den = 2 * c["tp"] + c["fp"] + c["fn"]
                out[b][t] = 2 * c["tp"] / den if den else 0.0
            else:
                out[b][t] = c["score"] / c["n"]
    flags = {t: (sum(cells[b, t]["flagged"] for b in BINS), sum(cells[b, t]["clean"] for b in BINS))
             for t in ("C3", "C6")}
    counts = {b: {t: cells[b, t]["n"] for t in TASKS} for b in BINS}
    return dict(cells=out, flags=flags, counts=counts, changed=dict(changed))


def check_against_report(name, raw, report_arm):
    """The as-submitted rescore must equal report.json, or the table is not trustworthy."""
    by_bin = report_arm["core"]["by_bin"]
    for b in BINS:
        for t in TASKS:
            ref = by_bin[str(b)][t]
            ref = ref.get("micro_f1") if t == "C3" else ref.get("mean_score")
            got = raw["cells"][b][t]
            if (ref is None) != (got is None) or (ref is not None and abs(ref - got) > 1e-9):
                raise SystemExit(f"{name} {BIN_LABEL[b]} {t}: rescored {got} but report.json has {ref}")


def headline(cells):
    return (cells[32768]["C3"] + cells[131072]["C3"]) / 2


def long_mean(cells):
    vals = [cells[b][t] for b in (32768, 131072) for t in TASKS]
    return sum(vals) / len(vals)


def collect():
    reports = {}
    rows = []
    for spec in ARMS:
        run = RUNS / spec["run"]
        if spec["run"] not in reports:
            reports[spec["run"]] = json.loads((run / "report.json").read_text(encoding="utf-8"))
        rep = reports[spec["run"]]
        arm = rep["arms"][spec["arm"]]
        split = arm["protocol"]["split"]
        packages = split_data(split)
        pred = run / "predictions" / f"{spec['arm']}-core.jsonl"
        raw = score_arm(pred, packages, fix=False)
        check_against_report(spec["arm"], raw, arm)
        fixed = score_arm(pred, packages, fix=True)
        ex = arm["execution"]
        rows.append(dict(
            spec, split=split, raw=raw, fixed=fixed,
            completed=arm["completed"], core_total=sum(sum(v.values()) for v in raw["counts"].values()),
            billed=arm["cost"]["newly_billed_usd"], logical=arm["cost"]["logical"]["known_usd"],
            terminal=ex.get("terminal_status", {}), reader_calls=ex.get("rlm", {}).get("reader_calls", 0),
            external=arm.get("external", {}),
        ))
    return reports, rows


# ---------- markdown ----------

def pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def cell5(cells, b, best=None):
    parts = []
    for t in TASKS:
        s = pct(cells[b][t])
        if best and best.get((b, t)):
            s = f"**{s}**"
        parts.append(s)
    return " / ".join(parts)


def best_marks(rows):
    """Best number-fixed value per (bin, task) among dev methods that obey the 32k limit."""
    pool = [r for r in rows if r["group"] == "dev" and r["limit_ok"] and not r.get("superseded")]
    marks = {}
    for b in BINS:
        for t in TASKS:
            top = max(r["fixed"]["cells"][b][t] or 0 for r in pool)
            for r in pool:
                if r["fixed"]["cells"][b][t] is not None and abs(r["fixed"]["cells"][b][t] - top) < 1e-12:
                    marks.setdefault(r["arm"], {})[(b, t)] = True
    for key, fn in (("headline", headline), ("long", long_mean)):
        top = max(fn(r["fixed"]["cells"]) for r in pool)
        for r in pool:
            if abs(fn(r["fixed"]["cells"]) - top) < 1e-12:
                marks.setdefault(r["arm"], {})[key] = True
    return marks


def b(s, on):
    return f"**{s}**" if on else s


def markdown(reports, rows):
    dev = [r for r in rows if r["group"] == "dev"]
    base = [r for r in rows if r["group"] == "base"]
    marks = best_marks(rows)
    dev_rep, base_rep = reports["dev-fix-2026-12-08"], reports["base-comparison-2026-12-08"]
    out = []
    w = out.append
    w("# Evaluation results\n")
    w("Every scored run so far, generated from the saved `report.json` and `predictions/` files by "
      "`python -m halo_eval.results` (run from `eval/`). The script rescores each saved answer with the "
      "contract scorer, checks the as-submitted numbers against `report.json`, and applies the number-format "
      "fix offline. It makes no model calls. Edit `ARMS` in `eval/halo_eval/results.py` to add a run.\n")
    w("Cells read **R1 exact / R2 mean F1 / C1 exact / C3 micro F1 / C6 exact**, in percent. "
      "C3 headline is the mean of the 32k and 128k C3 micro F1 (the official headline). "
      "Long mean is the plain mean of the ten 32k and 128k cells, a summary added here, not an official metric.\n")
    w("**Number fix** means `agent/conform.py` applied to every saved answer: number strings in integer fields "
      "become integers (`\"6\"` to `6`) and a single object is wrapped in a list where a list is required. "
      "Nothing else changes. It matters mostly for R1, where the RLM gave values as strings. "
      "`dev-fix-2026-12-08/analysis/conform-rescore.md` shows 30.1 for RLM 32k R2 at 128k because it scored the one "
      "failed item as 0; this file, like `report.json`, scores completed items only (31.3).\n")
    w("![Heatmap of dev results](results-heatmap.svg)\n")

    w("## Current best comparable numbers\n")
    w("Dev split (80 packages, 400 questions), Inkling 2 Mini, seed 17, "
      "number fix applied to every method. **Bold** is the best value in each column among methods that keep every "
      "request inside the 32k window. Direct reads the whole package (up to 128k), so it breaks the limit and is "
      "shown as a reference only. The superseded old-console RLM run is left out here.\n")
    w("| Method | Window | 8k | 32k | 128k | C3 headline | Long mean | Billed |")
    w("| --- | --- | --- | --- | --- | ---: | ---: | ---: |")
    order = sorted([r for r in dev if not r.get("superseded")],
                   key=lambda r: (not r["limit_ok"], -headline(r["fixed"]["cells"])))
    for r in order:
        m = marks.get(r["arm"], {})
        c = r["fixed"]["cells"]
        name = r["method"] + ("" if r["limit_ok"] else " *(reference)*")
        w(f"| {name} | {r['window']} | {cell5(c, 8192, m)} | {cell5(c, 32768, m)} | {cell5(c, 131072, m)} | "
          f"{b(pct(headline(c)), m.get('headline'))} | {b(pct(long_mean(c)), m.get('long'))} | ${r['billed']:.2f} |")
    w("")
    w("False positives on clean contracts (lower is better), number fix applied:\n")
    w("| Method | C3 false flags | C6 false accusations |")
    w("| --- | ---: | ---: |")
    for r in order:
        f = r["fixed"]["flags"]
        w(f"| {r['method']} | {f['C3'][0]}/{f['C3'][1]} | {f['C6'][0]}/{f['C6'][1]} |")
    w("")
    w("Takeaways from the numbers above:\n")
    w("- The RLM with an 8k window has the best C3 headline, the best long mean, the fewest false flags and the best "
      "R1 and C6 at 128k among methods inside the limit. It is weak on C1 and C6 at 32k, and on the 8k bin itself, where "
      "it trails a single direct call by 30 to 45 points on R2, C1 and C3.")
    w("- The RLM with a 32k window is best on the 8k bin (those packages fit, so it answers directly) and on R2 and C1 at 128k. "
      "Its C6 at 128k (11.5) is the weakest cell of any RLM row.")
    w("- Cutting the package to fit the window collapses at 128k, which is the case the RLM is for.")
    w("- C6 (compare documents) is the weakest task for every method inside the limit. Direct full context still leads on "
      "C1 and C6 in both long bins, so those are the gaps to close.\n")

    w("## All runs, as submitted and with the number fix\n")
    w("Each row shows the scores as the run produced them, then with the number fix. Bins with no change are the same on both lines.\n")
    for label, group, rep in (("Dev reruns, 8-9 Dec (dev split, 80 packages)", dev, dev_rep),
                              ("Base comparison, 8 Dec (locked test split, 120 packages)", base, base_rep)):
        w(f"### {label}\n")
        w("| Model | Method | Scoring | 8k | 32k | 128k | C3 headline |")
        w("| --- | --- | --- | --- | --- | --- | ---: |")
        for r in group:
            name = r["method"] + (" *(superseded)*" if r.get("superseded") else "")
            for tag, key in (("as submitted", "raw"), ("number fix", "fixed")):
                c = r[key]["cells"]
                w(f"| {r['model']} | {name} | {tag} | {cell5(c, 8192)} | {cell5(c, 32768)} | {cell5(c, 131072)} | {pct(headline(c))} |")
        w("")

    w("## Cost and run behaviour\n")
    w("*Billed* is the new OpenRouter charge first caused by that method. *Logical* prices every call the method "
      "used, including responses it reused from another method (8k direct calls are shared), so logical costs do not add up.\n")
    w("| Run | Model | Method | Completed | Billed | Logical | Terminal outcomes | Reader calls | Answers changed by number fix |")
    w("| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |")
    for r in dev + base:
        term = ", ".join(f"{k} {v}" for k, v in sorted(r["terminal"].items(), key=lambda kv: -kv[1]))
        ch = ", ".join(f"{k} {v}" for k, v in r["fixed"]["changed"].items() if v) or "none"
        w(f"| {r['run']} | {r['model']} | {r['method']} | {r['core_total']} | ${r['billed']:.2f} | ${r['logical']:.2f} | "
          f"{term} | {r['reader_calls']} | {ch} |")
    w("")
    w(f"Ledger totals: base comparison **${base_rep['billing']['known_billed_usd']:.2f}** (all six methods, "
      f"contract and public tests); dev reruns **${dev_rep['billing']['known_billed_usd']:.2f}** "
      "(all six dev methods, contract questions only). The base total covers the public benchmarks too, so its "
      "per-method charges are higher than a contracts-only run would be. Total so far "
      f"**${base_rep['billing']['known_billed_usd'] + dev_rep['billing']['known_billed_usd']:.2f}**.\n")

    w("## Public benchmarks (base comparison only)\n")
    w("Only the 8 Dec base run scored the public tests. Five suites use the same direct prompt for every method.\n")
    suites = list(base[0]["external"].keys())
    w("| Benchmark | " + " | ".join(f"{r['model'].split()[0]} {r['method'].split(',')[0].split(' (')[0]}" for r in base) + " |")
    w("| --- | " + " | ".join("---:" for _ in base) + " |")
    for s in suites:
        w(f"| {s} | " + " | ".join(pct(r["external"][s]["score"]) for r in base) + " |")
    w("")

    w("## What changed between runs\n")
    arm = {r["arm"]: r for r in rows}
    f2, w8 = arm["mini-rlm-s17-dev-fix2"], arm["mini-rlm-s17-dev-w8k"]
    f1 = arm["mini-rlm-s17-dev-fix1"]
    w("| When | Change | Effect on the numbers |")
    w("| --- | --- | --- |")
    w("| 8 Dec | **Base comparison** on the locked test split, original harness (PR history before #1). $9.03. | "
      "Flawed: direct answer limit 1024/2048 gave 373 empty answers; fixed-chunk readers hit their 384-token cap; "
      "the RLM hit the turn limit on 288 of 400 console items. Not comparable with the dev rows (different split and harness). |")
    w("| 8 Dec | **PR 1** harness fixes: answer limit 4096, RLM root 4096, reader 2048; new cut-to-32k baseline (M0c); "
      "Windows curl fix. Dev rerun `dev-fix1`, $1.93. | Direct empty answers fell to 27/400. RLM still 0 reader calls and "
      "175 of 265 long items at the turn limit. |")
    w("| 9 Dec | **PR 3** console usability fixes, rerun as `dev-fix2` (results in PR 5), $0.34. | RLM turn-limit stops 175 to 78; "
      f"C3 headline {pct(headline(f1['raw']['cells']))} to {pct(headline(f2['raw']['cells']))} as submitted. |")
    w("| 9 Dec | **Trace analysis** (PR 5). | R1 at 0% was a format bug: RLM gave `\"6\"` instead of `6`. |")
    w("| 9 Dec | **PR 6** `--conform-final` number fix and a window option; **PR 7** 8k-window runs (`dev-w8k`) and offline "
      f"rescore, $0.68. | Number fix lifts RLM 32k R1 at 128k from {pct(f2['raw']['cells'][131072]['R1'])} to "
      f"{pct(f2['fixed']['cells'][131072]['R1'])} and its C3 headline to {pct(headline(f2['fixed']['cells']))}. "
      f"RLM at 8k reaches a {pct(headline(w8['fixed']['cells']))} C3 headline. |")
    w("| 9 Dec | **PR 8** restructure into `halo_eval/`. | None: checked behaviour-identical. |")
    w("")
    w("Settings shared by every run: Inkling 2 Mini on DeepInfra via OpenRouter (Gemini 2.5 Flash-Lite on Google AI Studio "
      "in the base run), seed 17, temperature 0.6, top-p 0.95, effort low, one pass. One seed means differences of a few "
      "points are within noise: a dev cell has only 26-27 questions, so one question is about 4 points.\n")
    w("Sources: [dev report](dev-fix-2026-12-08/report.md), [number-fix rescore](dev-fix-2026-12-08/analysis/conform-rescore.md), "
      "[RLM trace analysis](dev-fix-2026-12-08/analysis/rlm-trace-analysis.md), "
      "[base comparison](base-comparison-2026-12-08/comparison.md).")
    return "\n".join(out) + "\n"


# ---------- heatmap ----------

RAMP = ["#f2f7fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _hex(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def colour(v):
    """Sequential blue, light (0%) to dark (100%), interpolated between ramp steps."""
    x = max(0.0, min(1.0, v)) * (len(RAMP) - 1)
    i = min(int(x), len(RAMP) - 2)
    a, c = _hex(RAMP[i]), _hex(RAMP[i + 1])
    f = x - i
    return "#" + "".join(f"{round(p + (q - p) * f):02x}" for p, q in zip(a, c))


def svg(rows):
    dev = sorted([r for r in rows if r["group"] == "dev"],
                 key=lambda r: (r.get("superseded", False), not r["limit_ok"], -headline(r["fixed"]["cells"])))
    marks = best_marks(rows)
    cw, ch, gap, label_w, top = 46, 30, 2, 290, 92
    group_gap = 12
    cols = [(bn, t) for bn in BINS for t in TASKS] + [("H", "C3 headline"), ("L", "Long mean")]
    xs = []
    x = label_w
    for i, col in enumerate(cols):
        if i and (i % 5 == 0):
            x += group_gap
        xs.append(x)
        x += cw + gap
    width = x + 16
    height = top + len(dev) * (ch + gap) + 70
    font = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}' {font}>",
         f"<rect width='{width}' height='{height}' fill='#ffffff'/>",
         "<text x='16' y='24' font-size='15' font-weight='600' fill='#1a1a1a'>Inkling 2 Mini, dev split, number fix applied (score %)</text>",
         "<text x='16' y='42' font-size='11.5' fill='#555'>Outlined cell: best among methods inside the 32k window. Hover a cell for details.</text>"]
    for k, bn in enumerate(BINS):
        x0, x1 = xs[k * 5], xs[k * 5 + 4] + cw
        s.append(f"<text x='{(x0 + x1) / 2}' y='64' font-size='12' font-weight='600' text-anchor='middle' fill='#1a1a1a'>{BIN_LABEL[bn]} packages</text>")
        s.append(f"<line x1='{x0}' x2='{x1}' y1='70' y2='70' stroke='#c8c8c8'/>")
    s.append(f"<text x='{(xs[15] + xs[16] + cw) / 2}' y='64' font-size='12' font-weight='600' text-anchor='middle' fill='#1a1a1a'>Summary</text>")
    for i, (bn, t) in enumerate(cols):
        lab = {"C3 headline": "C3 head", "Long mean": "Long"}.get(t, t)
        s.append(f"<text x='{xs[i] + cw / 2}' y='86' font-size='11' text-anchor='middle' fill='#555'>{lab}</text>")
    for j, r in enumerate(dev):
        y = top + j * (ch + gap)
        name = r["method"] + (" (reference)" if not r["limit_ok"] else "") + (" (superseded)" if r.get("superseded") else "")
        s.append(f"<text x='{label_w - 10}' y='{y + ch / 2 + 4}' font-size='12' text-anchor='end' fill='#1a1a1a'>{escape(name)}</text>")
        c = r["fixed"]["cells"]
        m = marks.get(r["arm"], {})
        for i, (bn, t) in enumerate(cols):
            if bn == "H":
                v, key, tip = headline(c), "headline", "C3 headline (mean of 32k and 128k C3 micro F1)"
            elif bn == "L":
                v, key, tip = long_mean(c), "long", "Mean of the ten 32k and 128k cells"
            else:
                v, key = c[bn][t], (bn, t)
                tip = f"{BIN_LABEL[bn]} {t} {METRIC[t]}, n={r['fixed']['counts'][bn][t]}; as submitted {pct(r['raw']['cells'][bn][t])}"
            fill = colour(v)
            ink = "#ffffff" if v >= 0.55 else "#1a1a1a"
            stroke = " stroke='#d1495b' stroke-width='2.5'" if m.get(key) else ""
            s.append(f"<g><title>{escape(r['method'])}: {escape(tip)}: {pct(v)}%</title>"
                     f"<rect x='{xs[i]}' y='{y}' width='{cw}' height='{ch}' rx='3' fill='{fill}'{stroke}/>"
                     f"<text x='{xs[i] + cw / 2}' y='{y + ch / 2 + 4}' font-size='11.5' text-anchor='middle' fill='{ink}'>{pct(v)}</text></g>")
    # Legend: the ramp with end labels.
    ly = top + len(dev) * (ch + gap) + 22
    steps = 40
    lw = 240
    for k in range(steps):
        s.append(f"<rect x='{label_w + k * lw / steps}' y='{ly}' width='{lw / steps + 0.5}' height='10' fill='{colour(k / (steps - 1))}'/>")
    s.append(f"<text x='{label_w - 6}' y='{ly + 9}' font-size='11' text-anchor='end' fill='#555'>0%</text>")
    s.append(f"<text x='{label_w + lw + 6}' y='{ly + 9}' font-size='11' fill='#555'>100%</text>")
    s.append(f"<text x='16' y='{ly + 34}' font-size='11' fill='#555'>R1, C1, C6 exact; R2 mean F1; C3 micro F1. Each dev cell has 26-27 questions (one question is about 4 points). Generated by python -m halo_eval.results.</text>")
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="fail if the saved files are out of date")
    args = p.parse_args()
    reports, rows = collect()
    files = {RUNS / "RESULTS.md": markdown(reports, rows), RUNS / "results-heatmap.svg": svg(rows)}
    if args.check:
        stale = [str(f) for f, text in files.items() if not f.exists() or f.read_text(encoding="utf-8") != text]
        if stale:
            sys.exit("Out of date: " + ", ".join(stale))
        print("Up to date.")
        return
    for f, text in files.items():
        write_atomic(f, text)
        print(f"Wrote {f}")


if __name__ == "__main__":
    main()
