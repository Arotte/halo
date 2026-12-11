"""Local: tables for the noise check from halo.json, vllm.json, weights.json (C:/proj/halo-workdir/smoke/noise)."""
import json
import math
import pathlib
import sys

D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "C:/proj/halo-workdir/smoke/noise")
h = json.loads((D / "halo.json").read_text())
v = json.loads((D / "vllm.json").read_text()) if (D / "vllm.json").exists() else {}
P = h["prefix"] - 1  # log-prob positions inside the shared prefix
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def stats(a, b):
    d = sorted(abs(x - y) for x, y in zip(a, b))
    if not d:
        return None
    return {"n": len(d), "mean": sum(d) / len(d), "p95": d[int(0.95 * (len(d) - 1))], "max": d[-1]}


def cat(pairs):
    a, b = [], []
    for x, y in pairs:
        n = min(len(x), len(y))
        a += x[:n]
        b += y[:n]
    return stats(a, b)


def fmt(s):
    return "n/a" if s is None else f"{s['n']} | {s['mean']:.4f} | {s['p95']:.4f} | {s['max']:.4f}"


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy) if sx and sy else float("nan")


def engine_tables(name, r, rows_ids):
    """r: dict with prefix, prefix_again, rows, (rows_again | rowA_again), trunc, batched_*/concurrent_*."""
    say(f"\n### {name}")
    say("| check | tokens | mean | p95 | max |")
    say("|---|---|---|---|---|")
    say(f"| determinism: prefix twice | {fmt(stats(r['prefix'], r['prefix_again']))} |")
    if "rowA_again" in r:
        say(f"| determinism: row 5 twice | {fmt(stats(r['rows'][rows_ids.index(5)], r['rowA_again']))} |")
    if "rows_again" in r:
        say(f"| determinism: all 8 rows twice | {fmt(cat(zip(r['rows'], r['rows_again'])))} |")
    for i, row in zip(rows_ids, r["rows"]):
        say(f"| causality: prefix alone vs row {i} (len {h['lengths'][i]}), prefix positions | "
            f"{fmt(stats(r['prefix'], row[:P]))} |")
    if "trunc" in r:
        full0 = r["rows"][rows_ids.index(0)]
        for L, t in r["trunc"].items():
            say(f"| causality: row 0 cut at {L} vs full row 0, positions < {L} | {fmt(stats(t, full0[:len(t)]))} |")
    for key in sorted(k for k in r if k.startswith(("batched_", "concurrent_"))):
        got = r[key]
        if key == "concurrent_rows":
            pairs = list(zip(got, r["rows"]))
        elif key == "concurrent_prefix_rows":
            pairs = [(got[0], r["prefix"])] + list(zip(got[1:], r["rows"]))
        else:  # rows 5 and 7
            pairs = [(got[0], r["rows"][rows_ids.index(5)]), (got[1], r["rows"][rows_ids.index(7)])]
        say(f"| {key} vs one at a time | {fmt(cat(pairs))} |")


say("# Noise check tables (nats per token, |difference|)")
say(f"Row lengths: {h['lengths']}; shared prefix {h['prefix']} tokens ({P} log-prob positions).")
say(f"Halo errors: {h.get('errors')}")
for ph, tags in h["phases"].items():
    for tag, r in tags.items():
        engine_tables(f"Halo {ph} {tag}", r, r["row_ids"])
for tag in ("base", "merged"):
    if tag in v:
        engine_tables(f"vLLM {tag}", v[tag], list(range(8)))

# cross-implementation on the same row, bs=1, no padding
say("\n### Same row, bs=1, across implementations (all tokens of the rows both have)")
say("| pair | tokens | mean | p95 | max |")
say("|---|---|---|---|---|")
H = h["phases"]


def rows_of(ph, tag, ids=range(8)):
    r = H.get(ph, {}).get(tag)
    if not r:
        return None
    m = dict(zip(r["row_ids"], r["rows"]))
    return [m[i] for i in ids] if all(i in m for i in ids) else None


cands = {
    "Halo bf16 flex base": rows_of("bf16_flex", "base"), "Halo bf16 flex adapter": rows_of("bf16_flex", "adapter"),
    "Halo fp32 flex base": rows_of("fp32_flex", "base"), "Halo fp32 flex adapter": rows_of("fp32_flex", "adapter"),
    "vLLM base": v.get("base", {}).get("rows"), "vLLM merged": v.get("merged", {}).get("rows"),
}
pairs = [("Halo bf16 flex adapter", "vLLM merged"), ("Halo bf16 flex base", "vLLM base"),
         ("Halo fp32 flex adapter", "vLLM merged"), ("Halo fp32 flex base", "vLLM base"),
         ("Halo bf16 flex base", "Halo fp32 flex base"), ("Halo bf16 flex adapter", "Halo fp32 flex adapter"),
         ("Halo bf16 flex adapter", "Halo bf16 flex base"), ("Halo fp32 flex adapter", "Halo fp32 flex base"),
         ("vLLM merged", "vLLM base")]
for a, b in pairs:
    if cands.get(a) and cands.get(b):
        say(f"| {a} vs {b} | {fmt(cat(zip(cands[a], cands[b])))} |")
# eager vs flex, rows 5-7
for tag in ("base", "adapter"):
    e, f = rows_of("bf16_eager", tag, (5, 6, 7)), rows_of("bf16_flex", tag, (5, 6, 7))
    if e and f:
        say(f"| Halo bf16 eager {tag} vs bf16 flex {tag} (rows 5-7) | {fmt(cat(zip(e, f)))} |")
    f32 = rows_of("fp32_flex", tag, (5, 6, 7))
    if e and f32:
        say(f"| Halo bf16 eager {tag} vs fp32 flex {tag} (rows 5-7) | {fmt(cat(zip(e, f32)))} |")

say("\n### Per-row gaps, adapter/merged and base/base")
say("| row | len | Halo bf16 adapter vs vLLM merged (mean/p95/max) | Halo bf16 base vs vLLM base | "
    "Halo fp32 adapter vs vLLM merged | Halo fp32 base vs vLLM base |")
say("|---|---|---|---|---|---|")
for i in range(8):
    cells = []
    for a, b in pairs[:4]:
        if cands.get(a) and cands.get(b):
            s = stats(cands[a][i], cands[b][i])
            cells.append(f"{s['mean']:.3f} / {s['p95']:.3f} / {s['max']:.2f}")
        else:
            cells.append("n/a")
    say(f"| {i} | {h['lengths'][i]} | " + " | ".join(cells) + " |")

say("\n### Do the adapter deltas agree? Pearson r per token of (adapter - base)")
say("| delta X | delta Y | tokens | r | rms X | rms Y |")
say("|---|---|---|---|---|---|")


def delta(a, b):
    return [x - y for ra, rb in zip(cands[a], cands[b]) for x, y in zip(ra, rb)] if cands.get(a) and cands.get(b) else None


dels = {"Halo bf16": delta("Halo bf16 flex adapter", "Halo bf16 flex base"),
        "Halo fp32": delta("Halo fp32 flex adapter", "Halo fp32 flex base"),
        "vLLM": delta("vLLM merged", "vLLM base")}
for x, y in (("Halo bf16", "vLLM"), ("Halo fp32", "vLLM"), ("Halo bf16", "Halo fp32")):
    if dels[x] and dels[y]:
        dx, dy = dels[x], dels[y]
        rms = lambda d: math.sqrt(sum(t * t for t in d) / len(d))
        say(f"| {x} | {y} | {len(dx)} | {corr(dx, dy):.3f} | {rms(dx):.4f} | {rms(dy):.4f} |")

if (D / "weights.json").exists():
    w = json.loads((D / "weights.json").read_text())
    say("\n### Weight check (merged vs bf16(base_fp32 + scale * B @ A))")
    say(f"tensors {w['n_tensors']}, elements {w['elements']:,}, exactly equal {w['equal']:,} "
        f"({100 * w['equal'] / w['elements']:.4f}%), max |diff| {w['max_abs_diff']:.3g}; r {w['r']}, alpha "
        f"{w['lora_alpha']}, rslora {w['use_rslora']}, scale used {w['scale_used']} (expected {w['scale_expected']}); "
        f"untouched sample equal: {w['untouched_sample']}")
(D / "tables.md").write_bytes(("\n".join(lines) + "\n").encode())

# ---- completion tokens (after the last <|message_model|>, what SFT trained) and signed means
MODEL_MARK = 200001
comp = []
for ids in h["ids"]:
    m = max(i for i, t in enumerate(ids) if t == MODEL_MARK)
    comp.append(m)  # log-prob index j scores token j+1, so j >= m covers the tokens after the marker


def comp_of(rows):
    return [r[m:] for r, m in zip(rows, comp)]


say(f"\n### Last assistant turn only (tokens after the last <|message_model|>: {sum(len(i) - m - 1 for i, m in zip(h['ids'], comp))} tokens)")
say("| pair | tokens | mean | p95 | max |")
say("|---|---|---|---|---|")
for a, b in pairs:
    if cands.get(a) and cands.get(b):
        say(f"| {a} vs {b} | {fmt(cat(zip(comp_of(cands[a]), comp_of(cands[b]))))} |")
say("| delta X | delta Y | tokens | r (completion tokens) |")
say("|---|---|---|---|")
cdel = {}
for k, (a, b) in {"Halo bf16": ("Halo bf16 flex adapter", "Halo bf16 flex base"),
                  "Halo fp32": ("Halo fp32 flex adapter", "Halo fp32 flex base"),
                  "vLLM": ("vLLM merged", "vLLM base")}.items():
    if cands.get(a) and cands.get(b):
        cdel[k] = [x - y for ra, rb in zip(comp_of(cands[a]), comp_of(cands[b])) for x, y in zip(ra, rb)]
for x, y in (("Halo bf16", "vLLM"), ("Halo fp32", "vLLM"), ("Halo bf16", "Halo fp32")):
    if x in cdel and y in cdel:
        say(f"| {x} | {y} | {len(cdel[x])} | {corr(cdel[x], cdel[y]):.3f} |")

say("\n### Mean NLL (nats/token): all tokens / last assistant turn")
say("| config | all tokens | last assistant turn |")
say("|---|---|---|")
for k, rows in cands.items():
    if rows:
        a = [t for r in rows for t in r]
        c = [t for r in comp_of(rows) for t in r]
        say(f"| {k} | {-sum(a) / len(a):.4f} | {-sum(c) / len(c):.4f} |")
say("\n### Per-row mean signed delta (adapter - base log-prob), all tokens")
say("| row | Halo bf16 | Halo fp32 | vLLM |")
say("|---|---|---|---|")
for i in range(8):
    cells = []
    for a, b in (("Halo bf16 flex adapter", "Halo bf16 flex base"), ("Halo fp32 flex adapter", "Halo fp32 flex base"),
                 ("vLLM merged", "vLLM base")):
        if cands.get(a) and cands.get(b):
            d = [x - y for x, y in zip(cands[a][i], cands[b][i])]
            cells.append(f"{sum(d) / len(d):+.4f}")
    say(f"| {i} | " + " | ".join(cells) + " |")
(D / "tables.md").write_bytes(("\n".join(lines) + "\n").encode())
