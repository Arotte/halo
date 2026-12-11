"""Compile the whole evaluation suite into one standalone HTML explorer.

    python -m halo_eval.explorer                      # writes eval-explorer.html
    python -m halo_eval.explorer --out /tmp/x.html --splits dev test --max-tokens 131072

The page has no external dependencies and works offline. It embeds the dev, test
and fresh contract packages (documents, questions, gold answers, provenance), the
everyday contracts, the ten public benchmarks, and any saved core predictions
under ../runs, scored per question with halo_eval/scoring/contracts.py. Package data is stored
gzip-compressed and decoded on demand in the browser (DecompressionStream:
Chrome 80+, Firefox 113+, Safari 16.4+). It contains gold answers: keep it out of
any model's context. Makes zero model calls.
"""
import argparse
import ast
import base64
import gzip
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from .paths import RUNS_DIR, contracts_dir, corpus_dir, data_dir, everyday_dir, external_dir
from .scoring.contracts import score

TASKS = ("R1", "R2", "C1", "C3", "C6")
SPLITS = ("dev", "test", "fresh")


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def unrepr(value):
    """The public benchmark files store lists and dicts as Python reprs; turn them back into data."""
    if isinstance(value, str) and value[:1] in "[{(" and value[-1:] in "]})":
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return value
    return value


class Blobs:
    """Collects gzip+base64 payloads, emitted as inert <script> tags and decoded lazily."""

    def __init__(self):
        self.items = []
        self.raw = 0

    def add(self, obj):
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        self.raw += len(data)
        self.items.append(base64.b64encode(gzip.compress(data, 9, mtime=0)).decode())
        return len(self.items) - 1

    def html(self):
        return "\n".join(f'<script type="application/x-gzip-b64" id="b{i}">{b}</script>'
                         for i, b in enumerate(self.items))


def account_of(questions):
    m = re.search(r"For account (.+?), as of (\d{4}-\d{2}-\d{2})", questions[0]["question"])
    return (m.group(1), m.group(2)) if m else (None, None)


def insertion_spans(doc_text, insertions):
    """Map provenance insertions (offsets in the source excerpt) to spans in the rendered document."""
    spans, shift = [], 0
    for pos, text in insertions:
        start = pos + shift
        if doc_text[start:start + len(text)] != text:
            return None
        spans.append([start, start + len(text)])
        shift += len(text)
    return spans


def load_runs(runs_dir, split_of):
    """Saved core predictions: {split: {pkg_id: {method: {task: answer}}}}, plus the method list."""
    found, methods = {}, []
    for path in sorted(runs_dir.glob("*/predictions/*.jsonl")) if runs_dir.exists() else []:
        rows = jsonl(path)
        splits = {split_of.get(r.get("id")) for r in rows} - {None}
        if not rows or len(splits) != 1 or not all("task" in r and "answer" in r for r in rows):
            continue  # not a core prediction file
        split = splits.pop()
        name = f"{path.parent.parent.name}/{path.stem}"
        methods.append({"name": name, "short": path.stem, "split": split, "count": len(rows)})
        for r in rows:
            found.setdefault(split, {}).setdefault(r["id"], {}).setdefault(name, {})[r["task"]] = r["answer"]
    return found, methods


def build_core(blobs, splits, max_tokens, runs, sources, warnings):
    out = {}
    panels = {}
    rp = contracts_dir(split="test") / "private/readability-panels.json"
    if rp.exists():
        p = json.loads(rp.read_text())
        panels = {i: "judge+human" if i in set(p.get("human_item_ids", [])) else "judge"
                  for i in p.get("pairwise_item_ids", [])}
    used_sources = set()
    for split in splits:
        d = contracts_dir(split=split)
        catalog = jsonl(d / "catalog.jsonl")
        gold = {g["id"]: g for g in jsonl(d / "private/gold.jsonl")}
        prov = {p["id"]: p for p in jsonl(d / "private/provenance.jsonl")}
        packages = []
        for row in catalog:
            if max_tokens and row["target_tokens"] > max_tokens:
                continue
            item = json.loads(gzip.decompress((d / row["path"]).read_bytes()))
            g = gold[row["id"]]
            pv = {x["document_id"]: x for x in prov.get(row["id"], {}).get("documents", [])}
            docs, texts = [], {}
            for doc in item["documents"]:
                did, text = doc["document_id"], doc["text"]
                texts[did] = text
                entry = {"id": did, "text": text}
                p = pv.get(did)
                if p:
                    used_sources.add(p["source_id"])
                    entry.update(source=p["source_id"], src_range=[p["source_start"], p["source_end"]])
                    spans = insertion_spans(text, p.get("insertions", []))
                    if spans is None:
                        warnings.append(f"{split}/{row['id']}/{did}: insertion offsets do not match the text")
                    else:
                        entry["ins"] = spans
                docs.append(entry)
            preds, scores = {}, {}
            for method, answers in runs.get(split, {}).get(row["id"], {}).items():
                preds[method], scores[method] = {}, {}
                for task in TASKS:
                    ans = answers.get(task)
                    r = score(task, ans, g["answers"][task], texts)
                    keep = {k: r[k] for k in ("score", "tp", "fp", "fn", "format_valid", "quotes_valid") if k in r}
                    for k in ("severity_correct", "severity_total"):
                        if k in r:
                            keep[k] = r[k]
                    preds[method][task] = {"answer": ans, "missing": task not in answers, **keep}
                    scores[method][task] = keep
            blob = blobs.add({"documents": docs, "questions": item["questions"], "gold": g["answers"], "preds": preds})
            account, as_of = account_of(item["questions"])
            a = g["answers"]
            packages.append({
                "id": row["id"], "bin": row["target_tokens"], "tokens": row["tokens"], "docs": len(docs),
                "chars": sum(len(t) for t in texts.values()), "account": account, "as_of": as_of,
                "c1": a["C1"]["verdict"], "fees": len(a["R2"]), "risks": len(a["C3"]),
                "rules": sorted({x["rule"] for x in a["C3"]}), "r1": a["R1"]["value"],
                "override": a["C6"]["override_id"] is not None, "clean_risks": g["clean_risks"],
                "clean_override": g["clean_override"], "canary": g["canary"],
                "panel": panels.get(row["id"]) if split == "test" else None,
                "scores": scores, "blob": blob})
        meta = {}
        for name in ("manifest.json", "validation.json"):
            if (d / name).exists():
                meta[name] = json.loads((d / name).read_text())
        out[split] = {"packages": packages, "meta": meta, "catalog_count": len(catalog)}
    src = {k: v for k, v in sources.items() if k in used_sources}
    return out, src


def build_everyday(blobs):
    d = everyday_dir()
    if not d.exists():
        return None
    gold = {g["id"]: g for g in jsonl(d / "gold.jsonl")}
    sources = {s["id"]: s for s in json.loads((d / "sources.json").read_text())}
    doc_blob, docs = {}, {}
    questions = []
    for q in jsonl(d / "inputs.jsonl"):
        did = q["document_id"]
        if did not in doc_blob:
            text = (d / q["document_path"]).read_text(encoding="utf-8")
            doc_blob[did] = blobs.add({"text": text})
            s = sources.get(did, {})
            docs[did] = {"blob": doc_blob[did], "chars": len(text),
                         **{k: s.get(k) for k in ("title", "publisher", "category", "license", "source_url",
                                                  "document_kind", "words")}}
        questions.append({**q, "gold": gold.get(q["id"])})
    return {"questions": questions, "documents": docs}


def build_external(blobs):
    d = external_dir()
    if not d.exists():
        return None
    manifest = json.loads((d / "manifest.json").read_text())
    suites = {}
    for name, info in manifest.items():
        sd = d / "data" / name
        if not (sd / "inputs.jsonl.gz").exists():
            continue
        gold = {g["id"]: g for g in jsonl(sd / "gold.jsonl.gz")}
        records = []
        for rec in jsonl(sd / "inputs.jsonl.gz"):
            g = gold.get(rec["id"], {})
            records.append({"input": {k: unrepr(v) for k, v in rec.items()},
                            "gold": {k: unrepr(v) for k, v in g.items()}})
        rows = []
        for r in records:
            inp = r["input"]
            text = next((inp[k] for k in ("question", "hypothesis", "sentence", "prompt") if isinstance(inp.get(k), str)), "")
            if not text and isinstance(inp.get("question"), list):
                text = json.dumps(inp["question"], ensure_ascii=False)
            ctx = inp.get("context") if isinstance(inp.get("context"), str) else inp.get("prompt", "")
            rows.append({"id": inp["id"], "preview": re.sub(r"\s+", " ", text)[-220:] if name == "s_niah" else re.sub(r"\s+", " ", text)[:220],
                         "chars": len(ctx) if isinstance(ctx, str) else 0,
                         "gold": gold_summary(name, r["gold"])})
        suites[name] = {"info": {k: v for k, v in info.items() if k != "files"}, "rows": rows,
                        "blob": blobs.add(records)}
    return suites


def gold_summary(name, g):
    for k in ("label", "answer", "numeric_answer", "labels", "answers", "pairs", "instruction_id_list", "ground_truth",
              "evidence_offsets"):
        if k in g:
            v = g[k]
            if k == "pairs":
                return f"{len(v)} pairs"
            if k == "evidence_offsets" and isinstance(v, dict):
                return f"{sum(1 for x in v.values() if x)} clause types with evidence"
            s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            return s[:120]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("eval-explorer.html"))
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="Skip core packages above this target length (e.g. 131072 drops 512k and saves ~60 MB).")
    ap.add_argument("--runs", type=Path, default=RUNS_DIR,
                    help="Folder of run directories with predictions/*.jsonl. Use --no-runs to skip.")
    ap.add_argument("--no-runs", action="store_true")
    ap.add_argument("--no-everyday", action="store_true")
    ap.add_argument("--no-external", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    blobs, warnings = Blobs(), []
    split_of = {}
    for s in args.splits:
        for r in jsonl(contracts_dir(split=s) / "catalog.jsonl"):
            split_of[r["id"]] = s
    runs, methods = ({}, []) if args.no_runs else load_runs(args.runs, split_of)
    sources = {}
    man = corpus_dir() / "edgar_manifest.jsonl"
    if man.exists():
        for r in jsonl(man):
            sources[r["source_id"]] = {k: r.get(k) for k in ("issuer_name", "filing_form", "filing_date",
                                                             "exhibit_type", "url", "accession", "split")}
    core, used_sources = build_core(blobs, args.splits, args.max_tokens, runs, sources, warnings)
    index = {
        "built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "options": {"splits": args.splits, "max_tokens": args.max_tokens},
        "core": core, "sources": used_sources, "methods": methods,
        "everyday": None if args.no_everyday else build_everyday(blobs),
        "external": None if args.no_external else build_external(blobs),
    }
    # Keys keep their historical names; the page shows them as labels.
    for name, path in (("validation-summary.json", data_dir() / "validation-summary.json"),
                       ("core/data/training-contamination.json", contracts_dir() / "training-contamination.json")):
        if path.exists():
            index.setdefault("extra_meta", {})[name] = json.loads(path.read_text())
    index_b64 = base64.b64encode(gzip.compress(json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode(),
                                               9, mtime=0)).decode()
    page = (TEMPLATE.replace("/*__CSS__*/", CSS).replace("/*__JS__*/", JS)
            .replace("__INDEX__", index_b64).replace("__BLOBS__", blobs.html())
            .replace("__TITLE__", html.escape("Halo eval explorer")))
    args.out.write_text(page, encoding="utf-8")
    size = args.out.stat().st_size
    n_pkg = sum(len(v["packages"]) for v in core.values())
    print(f"Wrote {args.out} ({size/1e6:.1f} MB; {n_pkg} packages, {len(methods)} prediction files, "
          f"{blobs.raw/1e6:.0f} MB uncompressed data) in {time.time()-t0:.1f}s.")
    for w in warnings[:20]:
        print("warning:", w, file=sys.stderr)


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>/*__CSS__*/</style></head>
<body>
<header><a href="#/" class="brand">Halo eval explorer</a><nav id="nav"></nav><span id="built"></span></header>
<main id="app"><p class="muted">Decoding index…</p></main>
<script type="application/x-gzip-b64" id="index">__INDEX__</script>
__BLOBS__
<script>/*__JS__*/</script>
</body></html>
"""

CSS = r"""
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6b6b70;--line:#e3e3e8;--card:#f7f7f9;--acc:#2f5bd3;--ok:#1f8a4c;--bad:#c4372f;--mid:#b7791f;
--gold:rgba(255,196,0,.38);--ins:rgba(80,140,255,.16);--pred:rgba(200,60,200,.25);--focus:rgba(255,120,0,.6)}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#e8e8ea;--mut:#9a9aa2;--line:#2c2c31;--card:#1c1c20;--acc:#7ea2ff;
--ok:#4cc27e;--bad:#ff6b61;--mid:#e0a84a;--gold:rgba(255,196,0,.3);--ins:rgba(80,140,255,.2);--pred:rgba(220,90,220,.32)}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;z-index:5;display:flex;gap:18px;align-items:center;padding:10px 20px;border-bottom:1px solid var(--line);background:var(--bg)}
header .brand{font-weight:650;color:var(--fg);text-decoration:none}#nav a{margin-right:14px;color:var(--mut);text-decoration:none}
#nav a.on{color:var(--fg);font-weight:600}#built{margin-left:auto;color:var(--mut);font-size:12px}
main{padding:18px 20px 60px;max-width:1600px;margin:0 auto}a{color:var(--acc)}
h1{font-size:20px;margin:4px 0 12px}h2{font-size:16px;margin:22px 0 8px}h3{font-size:14px;margin:14px 0 6px}
.muted{color:var(--mut)}.small{font-size:12px}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--mut);font-size:12px;position:sticky;top:45px;background:var(--bg);cursor:default}
th.sort{cursor:pointer}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tbody tr.click{cursor:pointer}tbody tr.click:hover{background:var(--card)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
.card .big{font-size:22px;font-weight:650}.pill{display:inline-block;padding:0 7px;border-radius:9px;font-size:11.5px;background:var(--card);border:1px solid var(--line);margin:1px 2px 1px 0;white-space:nowrap}
.pill.yes{color:var(--ok)}.pill.no{color:var(--bad)}.pill.nic{color:var(--mid)}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 12px}
input,select,button{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
button{cursor:pointer}button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.sc{display:inline-block;min-width:34px;text-align:center;border-radius:4px;font-size:12px;padding:0 3px;font-variant-numeric:tabular-nums}
.sc1{background:rgba(31,138,76,.18);color:var(--ok)}.sc0{background:rgba(196,55,47,.15);color:var(--bad)}.scp{background:rgba(183,121,31,.18);color:var(--mid)}
.split{display:grid;grid-template-columns:minmax(380px,40%) 1fr;gap:18px;align-items:start}
.split>.left{position:sticky;top:56px;max-height:calc(100vh - 70px);overflow:auto;padding-right:6px}
@media (max-width:1000px){.split{grid-template-columns:1fr}.split>.left{position:static;max-height:none}}
.q{border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.q .task{font-weight:650;margin-right:6px}.q pre,.json{white-space:pre-wrap;word-break:break-word;background:var(--card);border-radius:6px;padding:6px 8px;margin:6px 0;font-size:12px}
.ans{border-left:3px solid var(--line);padding-left:8px;margin:6px 0}.ans.gold{border-color:#e0b000}
.quote{cursor:pointer;text-decoration:underline dotted}
.doc{border:1px solid var(--line);border-radius:8px;margin-bottom:14px}
.doc>.dh{position:sticky;top:45px;background:var(--card);padding:6px 10px;border-bottom:1px solid var(--line);border-radius:8px 8px 0 0;display:flex;gap:10px;flex-wrap:wrap;align-items:baseline}
.doc>pre{margin:0;padding:10px 12px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
mark{background:none;color:inherit}mark.g{background:var(--gold);border-bottom:2px solid #e0b000}mark.i{background:var(--ins)}mark.p{background:var(--pred);outline:1px dashed rgba(200,60,200,.7)}
mark.g.p{background:linear-gradient(var(--gold),var(--pred))}.flash{animation:fl 1.6s}@keyframes fl{0%,40%{box-shadow:0 0 0 3px var(--focus)}100%{box-shadow:none}}
.legend mark{padding:0 4px;margin-right:6px}.bar{height:8px;background:var(--acc);border-radius:4px;opacity:.75}
details>summary{cursor:pointer;color:var(--mut)}.kv td:first-child{color:var(--mut);white-space:nowrap;width:1%}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 14px}.tabs a{padding:3px 10px;border:1px solid var(--line);border-radius:14px;text-decoration:none;color:var(--fg)}
.tabs a.on{background:var(--acc);border-color:var(--acc);color:#fff}
"""

JS = r"""
'use strict';
const $=s=>document.querySelector(s), app=$('#app');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>n==null?'–':Number(n).toLocaleString('en-US');
const pct=x=>x==null?'–':(100*x).toFixed(1)+'%';
const binName=b=>({8192:'8k',32768:'32k',131072:'128k',524288:'512k'}[b]||b);
const cache=new Map();
async function decode(id){
  if(cache.has(id))return cache.get(id);
  const p=(async()=>{const el=document.getElementById(id);const bin=Uint8Array.from(atob(el.textContent),c=>c.charCodeAt(0));
    const txt=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).text();return JSON.parse(txt)})();
  cache.set(id,p);return p;
}
const blob=i=>decode('b'+i);
let IX=null;
const scClass=s=>s==null?'':s>=0.999?'sc1':s<=0.001?'sc0':'scp';
const scCell=r=>r==null?'<span class="muted">·</span>':`<span class="sc ${scClass(r.score)}" title="tp ${r.tp} fp ${r.fp} fn ${r.fn}${r.format_valid?'':' · invalid format'}${r.format_valid&&!r.quotes_valid?' · bad quote':''}">${r.score==null?'–':(r.score*100).toFixed(0)}</span>`;
const verdictPill=v=>`<span class="pill ${v==='yes'?'yes':v==='no'?'no':'nic'}">${esc(v)}</span>`;

function nav(){
  const h=location.hash||'#/';const items=[['#/','Overview']];
  for(const s of Object.keys(IX.core))items.push(['#/split/'+s,s]);
  if(IX.methods.length)items.push(['#/runs','Runs']);
  if(IX.everyday)items.push(['#/everyday','Everyday']);
  if(IX.external)items.push(['#/external','Public benchmarks']);
  $('#nav').innerHTML=items.map(([k,l])=>`<a href="${k}" class="${(h===k||(k!=='#/'&&h.startsWith(k)))?'on':''}">${esc(l)}</a>`).join('');
}

// ---------- aggregation of run scores (matches report.md conventions)
function aggregate(method,split,pkgs){
  const out={};
  for(const p of pkgs){const s=p.scores[method];if(!s)continue;
    const b=out[p.bin]??={};
    for(const t of ['R1','R2','C1','C3','C6']){const r=s[t];if(!r)continue;const a=b[t]??={n:0,sum:0,tp:0,fp:0,fn:0};a.n++;a.sum+=r.score;a.tp+=r.tp;a.fp+=r.fp;a.fn+=r.fn}}
  for(const b of Object.values(out))for(const [t,a] of Object.entries(b)){a.value=t==='C3'?((2*a.tp+a.fp+a.fn)?2*a.tp/(2*a.tp+a.fp+a.fn):0):a.sum/a.n}
  return out;
}

// ---------- overview
function overview(){
  const c=IX.core;let h=`<h1>Evaluation suite</h1><div class="cards">`;
  for(const [s,v] of Object.entries(c)){const q=v.packages.length*5;
    h+=`<a class="card" style="text-decoration:none;color:inherit" href="#/split/${s}"><div class="muted">core · ${s}</div><div class="big">${fmt(v.packages.length)} packages</div><div class="muted">${fmt(q)} questions${v.packages.length<v.catalog_count?` · ${v.catalog_count-v.packages.length} skipped by --max-tokens`:''}</div></a>`}
  if(IX.everyday)h+=`<a class="card" style="text-decoration:none;color:inherit" href="#/everyday"><div class="muted">everyday contracts</div><div class="big">${IX.everyday.questions.length} questions</div><div class="muted">${Object.keys(IX.everyday.documents).length} documents</div></a>`;
  if(IX.external){const n=Object.values(IX.external).reduce((a,s)=>a+s.rows.length,0);h+=`<a class="card" style="text-decoration:none;color:inherit" href="#/external"><div class="muted">public benchmarks</div><div class="big">${fmt(n)} records</div><div class="muted">${Object.keys(IX.external).length} suites</div></a>`}
  if(IX.methods.length)h+=`<a class="card" style="text-decoration:none;color:inherit" href="#/runs"><div class="muted">saved predictions</div><div class="big">${IX.methods.length} files</div><div class="muted">scored with core/verify.py</div></a>`;
  h+=`</div>`;
  for(const [s,v] of Object.entries(c)){
    const P=v.packages,bins=[...new Set(P.map(p=>p.bin))].sort((a,b)=>a-b);
    const row=(label,f)=>`<tr><td>${label}</td>${bins.map(b=>`<td class="num">${fmt(P.filter(p=>p.bin===b&&f(p)).length)}</td>`).join('')}<td class="num"><b>${fmt(P.filter(f).length)}</b></td></tr>`;
    h+=`<h2>${s} split</h2><table style="max-width:820px"><thead><tr><th>Packages</th>${bins.map(b=>`<th class="num">${binName(b)}</th>`).join('')}<th class="num">all</th></tr></thead><tbody>
    ${row('total',()=>true)}${row('C1 = yes',p=>p.c1==='yes')}${row('C1 = no',p=>p.c1==='no')}${row('C1 = not_in_contract',p=>p.c1==='not_in_contract')}
    ${row('C3 risk-free (clean_risks)',p=>p.clean_risks)}${row('C6 no override (clean_override)',p=>p.clean_override)}${row('canary',p=>p.canary)}
    ${s==='test'?row('C1 readability panel',p=>p.panel):''}</tbody></table>`;
    const rules=new Counter();P.forEach(p=>p.rules.forEach(r=>rules.add(r)));
    const fees=new Counter();P.forEach(p=>fees.add(p.fees));
    h+=`<div class="small muted" style="margin-top:6px">C3 rules: ${rules.entries().map(([k,n])=>`<span class="pill">${esc(k)} ${n}</span>`).join('')}</div>
    <div class="small muted">R2 fee counts: ${fees.entries().sort((a,b)=>a[0]-b[0]).map(([k,n])=>`<span class="pill">${k} fees: ${n}</span>`).join('')}</div>
    <details><summary>manifest and validation</summary><pre class="json">${esc(JSON.stringify(v.meta,null,2))}</pre></details>`;
  }
  if(IX.extra_meta)h+=`<h2>Other metadata</h2><details><summary>validation summary and training contamination</summary><pre class="json">${esc(JSON.stringify(IX.extra_meta,null,2))}</pre></details>`;
  h+=`<p class="small muted" style="margin-top:30px">This page contains gold answers. Keep it out of any model context.</p>`;
  app.innerHTML=h;
}
class Counter extends Map{add(k){this.set(k,(this.get(k)||0)+1)}entries(){return [...super.entries()].sort((a,b)=>b[1]-a[1])}}

// ---------- split list
const state={};
function splitView(split){
  const v=IX.core[split];const st=state[split]??={q:'',bin:'',c1:'',flag:'',method:'',fail:'',sort:'bin',dir:1};
  const methods=IX.methods.filter(m=>m.split===split);
  const bins=[...new Set(v.packages.map(p=>p.bin))].sort((a,b)=>a-b);
  const sel=(k,opts)=>`<select data-k="${k}">${opts.map(([val,l])=>`<option value="${esc(val)}" ${String(st[k])===String(val)?'selected':''}>${esc(l)}</option>`).join('')}</select>`;
  app.innerHTML=`<h1>${esc(split)} split <span class="muted small">${v.packages.length} packages · click a row to open it</span></h1>
  <div class="filters"><input data-k="q" placeholder="search id, account, rule…" value="${esc(st.q)}" size="28">
  ${sel('bin',[['','all lengths'],...bins.map(b=>[b,binName(b)])])}
  ${sel('c1',[['','any C1 verdict'],['yes','C1 yes'],['no','C1 no'],['not_in_contract','C1 not_in_contract']])}
  ${sel('flag',[['','any flags'],['clean_risks','risk-free (C3 empty)'],['clean_override','no override (C6)'],['canary','canary'],['panel','readability panel']])}
  ${methods.length?sel('method',[['','no run'],...methods.map(m=>[m.name,m.short])]):''}
  ${methods.length?sel('fail',[['','all rows'],...['R1','R2','C1','C3','C6'].map(t=>[t,'run misses '+t]),['any','run misses any task']]):''}
  <span id="count" class="muted"></span></div><div id="agg"></div><table><thead id="th"></thead><tbody id="tb"></tbody></table>`;
  app.querySelectorAll('[data-k]').forEach(el=>el.addEventListener('input',()=>{st[el.dataset.k]=el.value;draw()}));
  function draw(){
    const q=st.q.toLowerCase();
    let rows=v.packages.filter(p=>(!st.bin||p.bin==st.bin)&&(!st.c1||p.c1===st.c1)&&(!st.flag||p[st.flag])&&
      (!q||[p.id,p.account,p.rules.join(' '),p.as_of].join(' ').toLowerCase().includes(q)));
    const m=st.method;
    if(m&&st.fail)rows=rows.filter(p=>{const s=p.scores[m];if(!s)return false;return st.fail==='any'?Object.values(s).some(r=>r.score<0.999):s[st.fail]&&s[st.fail].score<0.999});
    const key=st.sort,dir=st.dir;
    const val=p=>key.startsWith('s:')?(p.scores[m]?.[key.slice(2)]?.score??-1):p[key];
    rows.sort((a,b)=>{const x=val(a),y=val(b);return (x>y?1:x<y?-1:(a.bin-b.bin)||a.id.localeCompare(b.id))*dir});
    const cols=[['id','Package'],['bin','Length'],['tokens','Tokens',1],['docs','Docs',1],['account','Account'],['as_of','As of'],['r1','R1 days',1],['fees','R2 fees',1],['c1','C1'],['risks','C3 risks',1],['override','C6 override']];
    if(m)cols.push(...['R1','R2','C1','C3','C6'].map(t=>['s:'+t,t,1]));
    $('#th').innerHTML='<tr>'+cols.map(([k,l,n])=>`<th class="sort ${n?'num':''}" data-s="${k}">${l}${st.sort===k?(dir>0?' ▲':' ▼'):''}</th>`).join('')+'</tr>';
    $('#th').querySelectorAll('th').forEach(th=>th.onclick=()=>{if(st.sort===th.dataset.s)st.dir*=-1;else{st.sort=th.dataset.s;st.dir=1}draw()});
    $('#tb').innerHTML=rows.map(p=>`<tr class="click" data-id="${p.id}"><td class="mono">${p.id}${p.canary?' <span class="pill">canary</span>':''}${p.panel?` <span class="pill">${p.panel}</span>`:''}</td><td>${binName(p.bin)}</td><td class="num">${fmt(p.tokens)}</td><td class="num">${p.docs}</td>
      <td>${esc(p.account)}</td><td class="mono">${esc(p.as_of)}</td><td class="num">${p.r1}</td><td class="num">${p.fees}</td><td>${verdictPill(p.c1)}</td>
      <td class="num" title="${esc(p.rules.join(', '))}">${p.risks}</td><td>${p.override?'yes':'<span class="muted">none</span>'}</td>
      ${m?['R1','R2','C1','C3','C6'].map(t=>`<td class="num">${scCell(p.scores[m]?.[t])}</td>`).join(''):''}</tr>`).join('');
    $('#tb').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>location.hash=`#/pkg/${split}/${tr.dataset.id}`+(m?'?m='+encodeURIComponent(m):''));
    $('#count').textContent=`${rows.length} shown`;
    if(m){const a=aggregate(m,split,rows);$('#agg').innerHTML=aggTable(a,`${m} on the ${rows.length} rows shown`)}else $('#agg').innerHTML='';
  }
  draw();
}
function aggTable(a,title){
  const bins=Object.keys(a).sort((x,y)=>x-y);
  return `<div class="small muted">${esc(title)}: R1/C1/C6 exact, R2 mean F1, C3 micro F1 per length</div><table style="max-width:760px;margin-bottom:12px"><thead><tr><th>Length</th>${['R1','R2','C1','C3','C6'].map(t=>`<th class="num">${t}</th>`).join('')}</tr></thead><tbody>
  ${bins.map(b=>`<tr><td>${binName(b)}</td>${['R1','R2','C1','C3','C6'].map(t=>{const x=a[b][t];return `<td class="num">${x?pct(x.value)+` <span class="muted small">(${x.n})</span>`:'–'}</td>`}).join('')}</tr>`).join('')}</tbody></table>`;
}

// ---------- runs
function runsView(){
  let h=`<h1>Saved predictions</h1><p class="muted">Each answer was re-scored at build time with <span class="mono">halo_eval/scoring/contracts.py</span>. Open a split and pick a run to filter by misses.</p>`;
  for(const m of IX.methods){const P=IX.core[m.split].packages;h+=`<h2>${esc(m.name)} <span class="muted small">${m.split} · ${m.count} answers</span> <a class="small" href="#/split/${m.split}" onclick="state['${m.split}']={...(state['${m.split}']||{q:'',bin:'',c1:'',flag:'',fail:'',sort:'bin',dir:1}),method:'${esc(m.name)}'}">browse</a></h2>`+aggTable(aggregate(m.name,m.split,P),m.short)}
  app.innerHTML=h;
}

// ---------- package view
function spansFor(doc,gold,pred){
  const marks=[];
  for(const [s,e] of doc.ins||[])marks.push([s,e,'i','']);
  for(const g of gold)if(g.document_id===doc.id&&g.start!=null)marks.push([g.start,g.end,'g',g.label]);
  for(const p of pred)if(p.document_id===doc.id&&p.quote){const r=findQuote(doc.text,p.quote);if(r)marks.push([r[0],r[1],'p',p.label])}
  return marks;
}
function findQuote(text,q){
  let i=text.indexOf(q);if(i>=0)return [i,i+q.length];
  const parts=q.trim().split(/\s+/).map(s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'));if(!parts.length||parts.length>200)return null;
  try{const m=new RegExp(parts.join('\\s+')).exec(text);return m?[m.index,m.index+m[0].length]:null}catch{return null}
}
function renderText(text,marks){
  if(!marks.length)return esc(text);
  const pts=new Set([0,text.length]);marks.forEach(([s,e])=>{pts.add(s);pts.add(e)});const P=[...pts].sort((a,b)=>a-b);
  let out='';
  for(let k=0;k<P.length-1;k++){const a=P[k],b=P[k+1];if(a===b)continue;
    const act=marks.filter(m=>m[0]<=a&&m[1]>=b);const seg=esc(text.slice(a,b));
    if(!act.length){out+=seg;continue}
    const cls=[...new Set(act.map(m=>m[2]))].join(' ');const lab=[...new Set(act.filter(m=>m[3]).map(m=>(m[2]==='g'?'gold ':'pred ')+m[3]))];
    const id=act.filter(m=>m[2]!=='i').map(m=>`${m[2]}-${m[3]}`.replace(/[^\w-]/g,'_'))[0];
    out+=`<mark class="${cls}"${lab.length?` title="${esc(lab.join(' · '))}"`:''}${id&&a===Math.min(...act.filter(m=>m[2]!=='i').map(m=>m[0]))?` data-a="${id}"`:''}>${seg}</mark>`}
  return out;
}
const goldRows=g=>{const rows=[];for(const t of ['R1','R2','C1','C3','C6']){const v=g[t];(Array.isArray(v)?v:[v]).forEach((r,i)=>r&&rows.push({...r,label:Array.isArray(v)?`${t}#${i+1}`:t}))}return rows};
const predRows=pm=>{const rows=[];if(!pm)return rows;for(const t of ['R1','R2','C1','C3','C6']){const v=pm[t]?.answer;(Array.isArray(v)?v:[v]).forEach((r,i)=>r&&typeof r==='object'&&rows.push({...r,label:Array.isArray(v)?`${t}#${i+1}`:t}))}return rows};

function answerHtml(task,ans,kind,labelBase){
  if(ans==null)return '<span class="muted">no answer</span>';
  const one=(r,lab)=>{if(r==null||typeof r!=='object')return `<pre>${esc(JSON.stringify(r))}</pre>`;
    const fields=Object.entries(r).filter(([k])=>!['quote','start','end'].includes(k)).map(([k,v])=>`<b>${esc(k)}</b> ${esc(typeof v==='object'?JSON.stringify(v):v)}`).join(' · ');
    const key=`${kind}-${lab}`.replace(/[^\w-]/g,'_');const q=r.quote?`<div class="quote" data-j="${key}" data-doc="${esc(r.document_id)}">“${esc(r.quote)}”</div>`:'';
    return `<div>${fields}</div>${q}`};
  if(Array.isArray(ans))return ans.length?ans.map((r,i)=>`<div style="margin:4px 0">${one(r,`${labelBase}#${i+1}`)}</div>`).join(''):'<span class="muted">[] (empty list)</span>';
  return one(ans,labelBase);
}

async function pkgView(split,id,params){
  const meta=IX.core[split]?.packages.find(p=>p.id===id);if(!meta){app.innerHTML='<p>Unknown package.</p>';return}
  app.innerHTML=`<p class="muted">Decoding package ${esc(id)} (${fmt(meta.chars)} characters)…</p>`;
  const d=await blob(meta.blob);
  const methods=Object.keys(d.preds);let m=params.get('m');if(m&&!d.preds[m])m=null;
  const pos=IX.core[split].packages.indexOf(meta),prev=IX.core[split].packages[pos-1],next=IX.core[split].packages[pos+1];
  const link=p=>p?`#/pkg/${split}/${p.id}${m?'?m='+encodeURIComponent(m):''}`:'';
  let h=`<div class="filters"><a href="#/split/${split}">← ${split}</a>${prev?`<a href="${link(prev)}">‹ prev</a>`:''}${next?`<a href="${link(next)}">next ›</a>`:''}
  <h1 style="margin:0 8px" class="mono">${esc(id)}</h1><span class="pill">${binName(meta.bin)} · ${fmt(meta.tokens)} tokens</span><span class="pill">${meta.docs} documents</span>
  ${meta.canary?'<span class="pill">canary</span>':''}${meta.clean_risks?'<span class="pill">risk-free</span>':''}${meta.clean_override?'<span class="pill">no override</span>':''}${meta.panel?`<span class="pill">readability ${meta.panel}</span>`:''}
  ${methods.length?`<select id="msel"><option value="">no predictions</option>${methods.map(x=>`<option ${x===m?'selected':''}>${esc(x)}</option>`).join('')}</select>`:''}</div>
  <div class="split"><div class="left">`;
  for(const q of d.questions){const t=q.task;const pr=m?d.preds[m][t]:null;
    h+=`<div class="q"><div><span class="task">${t}</span>${pr?scCell(pr):''}${pr&&!pr.format_valid?' <span class="pill no">invalid format</span>':''}${pr&&pr.format_valid&&!pr.quotes_valid?' <span class="pill no">quote not found</span>':''}${pr?.severity_total?` <span class="pill">severity ${pr.severity_correct}/${pr.severity_total}</span>`:''}</div>
    <div>${esc(q.question)}</div>
    <details><summary class="small">response schema${q.playbook?' and playbook':''}</summary><pre>${esc(JSON.stringify(q.response_schema,null,1))}</pre>${q.playbook?`<table class="small">${q.playbook.map(r=>`<tr><td class="mono">${esc(r.rule)}</td><td>${esc(r.severity)}</td><td>${esc(r.condition)}</td></tr>`).join('')}</table>`:''}</details>
    <div class="ans gold"><div class="small muted">gold</div>${answerHtml(t,d.gold[t],'g',t)}</div>
    ${pr?`<div class="ans"><div class="small muted">${esc(m.split('/').pop())}</div>${answerHtml(t,pr.answer,'p',t)}</div>`:''}</div>`}
  h+=`</div><div><div class="legend small muted" style="margin-bottom:8px"><mark class="g">gold quote</mark><mark class="i">synthetic insertion (not in source filing)</mark>${m?'<mark class="p">predicted quote</mark>':''} Click a quote on the left to jump to it. Ctrl+F searches the documents.</div>`;
  const G=goldRows(d.gold),PR=m?predRows(d.preds[m]):[];
  for(const doc of d.documents){const src=doc.source?IX.sources[doc.source]:null;
    h+=`<div class="doc" id="doc-${esc(doc.id)}"><div class="dh"><b class="mono">[${esc(doc.id)}]</b><span class="muted small">${fmt(doc.text.length)} chars</span>
    ${doc.source?`<span class="small muted mono" title="source chars ${doc.src_range}">${esc(doc.source)}</span>`:''}${src?`<span class="small">${esc(src.issuer_name)} · ${esc(src.filing_form)} ${esc(src.exhibit_type)} · ${esc(src.filing_date)} · <a href="${esc(src.url)}" target="_blank" rel="noopener">SEC</a></span>`:''}
    ${G.filter(g=>g.document_id===doc.id).map(g=>`<span class="pill">${esc(g.label)}</span>`).join('')}</div><pre>${renderText(doc.text,spansFor(doc,G,PR))}</pre></div>`}
  h+=`</div></div>`;
  app.innerHTML=h;
  $('#msel')?.addEventListener('change',e=>location.hash=`#/pkg/${split}/${id}`+(e.target.value?'?m='+encodeURIComponent(e.target.value):''));
  app.querySelectorAll('.quote').forEach(el=>el.onclick=()=>{const key=el.dataset.j.replace(/[^\w-]/g,'_');let t=app.querySelector(`mark[data-a="${key}"]`);
    if(!t){t=document.getElementById('doc-'+el.dataset.doc)}if(t){t.scrollIntoView({block:'center'});t.classList.remove('flash');void t.offsetWidth;t.classList.add('flash')}});
  scrollTo(0,0);
}

// ---------- everyday
function everydayView(){
  const E=IX.everyday;const st=state.everyday??={q:'',v:''};
  app.innerHTML=`<h1>Everyday contracts <span class="muted small">${E.questions.length} questions over ${Object.keys(E.documents).length} documents</span></h1>
  <div class="filters"><input id="eq" placeholder="search question or document" value="${esc(st.q)}" size="32"><select id="ev"><option value="">any verdict</option><option>yes</option><option>no</option><option>not_in_contract</option></select><span id="count" class="muted"></span></div>
  <table><thead><tr><th>ID</th><th>Document</th><th>Category</th><th>Question</th><th>Gold</th></tr></thead><tbody id="tb"></tbody></table>`;
  $('#ev').value=st.v;
  const draw=()=>{const q=st.q.toLowerCase();const rows=E.questions.filter(x=>(!st.v||x.gold?.verdict===st.v)&&(!q||(x.id+' '+x.question+' '+(E.documents[x.document_id]?.title||'')).toLowerCase().includes(q)));
    $('#tb').innerHTML=rows.map(x=>{const doc=E.documents[x.document_id]||{};return `<tr class="click" data-id="${esc(x.id)}"><td class="mono">${esc(x.id)}</td><td>${esc(doc.title||x.document_id)}</td><td class="small">${esc(doc.category)}</td><td>${esc(x.question)}</td><td>${verdictPill(x.gold?.verdict)}</td></tr>`}).join('');
    $('#tb').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>location.hash='#/everyday/'+tr.dataset.id);$('#count').textContent=rows.length+' shown'};
  $('#eq').oninput=e=>{st.q=e.target.value;draw()};$('#ev').oninput=e=>{st.v=e.target.value;draw()};draw();
}
async function everydayItem(id){
  const E=IX.everyday;const x=E.questions.find(q=>q.id===id);if(!x){app.innerHTML='Unknown question.';return}
  const doc=E.documents[x.document_id];const d=await blob(doc.blob);
  const others=E.questions.filter(q=>q.document_id===x.document_id);
  const marks=(x.gold?.evidence||[]).map((e,i)=>[e.start,e.end,'g','evidence '+(i+1)]);
  app.innerHTML=`<div class="filters"><a href="#/everyday">← everyday</a></div><div class="split"><div class="left">
  ${others.map(q=>`<div class="q" ${q.id===id?'style="border-color:var(--acc)"':''}><div><a class="mono" href="#/everyday/${esc(q.id)}">${esc(q.id)}</a> ${verdictPill(q.gold?.verdict)} <span class="pill">${esc(q.task)}</span></div><div>${esc(q.question)}</div>
  ${(q.gold?.evidence||[]).map(e=>`<div class="ans gold small">“${esc(e.text)}” <span class="muted">[${e.start}, ${e.end})</span></div>`).join('')}</div>`).join('')}
  <table class="kv small">${Object.entries(doc).filter(([k])=>!['blob'].includes(k)).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${k==='source_url'?`<a href="${esc(v)}" target="_blank" rel="noopener">${esc(v)}</a>`:esc(v)}</td></tr>`).join('')}</table>
  </div><div><div class="doc"><div class="dh"><b>${esc(doc.title||x.document_id)}</b><span class="muted small">${fmt(d.text.length)} chars</span></div><pre>${renderText(d.text,marks)}</pre></div></div></div>`;
  app.querySelector('mark.g')?.scrollIntoView({block:'center'});
}

// ---------- external
function externalView(suite){
  const X=IX.external;suite=suite||Object.keys(X)[0];const S=X[suite];const st=state['x:'+suite]??={q:''};
  app.innerHTML=`<h1>Public benchmarks</h1><div class="tabs">${Object.entries(X).map(([k,v])=>`<a href="#/external/${k}" class="${k===suite?'on':''}">${esc(k)} <span class="small">${v.rows.length}</span></a>`).join('')}</div>
  <table class="kv small" style="max-width:1000px">${Object.entries(S.info).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${typeof v==='string'&&/^https?:/.test(v)?`<a href="${esc(v)}" target="_blank" rel="noopener">${esc(v)}</a>`:esc(typeof v==='object'?JSON.stringify(v):v)}</td></tr>`).join('')}</table>
  <div class="filters"><input id="xq" placeholder="search id, text or answer" value="${esc(st.q)}" size="32"><span id="count" class="muted"></span></div>
  <table><thead><tr><th>ID</th><th>Input</th><th class="num">Context chars</th><th>Gold</th></tr></thead><tbody id="tb"></tbody></table>`;
  const draw=()=>{const q=st.q.toLowerCase();const rows=S.rows.map((r,i)=>[r,i]).filter(([r])=>!q||(r.id+' '+r.preview+' '+r.gold).toLowerCase().includes(q));
    $('#tb').innerHTML=rows.map(([r,i])=>`<tr class="click" data-i="${i}"><td class="mono small">${esc(r.id)}</td><td>${esc(r.preview)}</td><td class="num">${r.chars?fmt(r.chars):''}</td><td class="small">${esc(r.gold)}</td></tr>`).join('');
    $('#tb').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>location.hash=`#/external/${suite}/${tr.dataset.i}`);$('#count').textContent=rows.length+' shown'};
  $('#xq').oninput=e=>{st.q=e.target.value;draw()};draw();
}
async function externalItem(suite,i){
  const S=IX.external[suite];const recs=await blob(S.blob);i=+i;const r=recs[i];if(!r){app.innerHTML='Unknown record.';return}
  const inp=r.input,g=r.gold;
  let marks=[];const off=g.evidence_offsets;
  if(Array.isArray(off))marks=off.map(([s,e],k)=>[s,e,'g','evidence '+(k+1)]);
  else if(off&&typeof off==='object')for(const [k,v] of Object.entries(off))(v||[]).forEach(([s,e])=>marks.push([s,e,'g',k]));
  const longKeys=Object.keys(inp).filter(k=>typeof inp[k]==='string'&&inp[k].length>600);
  const body=Object.entries(inp).filter(([k])=>!longKeys.includes(k)).map(([k,v])=>`<h3>${esc(k)}</h3>${typeof v==='string'?`<div class="json">${esc(v)}</div>`:`<pre class="json">${esc(JSON.stringify(v,null,2))}</pre>`}`).join('');
  app.innerHTML=`<div class="filters"><a href="#/external/${suite}">← ${esc(suite)}</a>${i>0?`<a href="#/external/${suite}/${i-1}">‹ prev</a>`:''}${i<recs.length-1?`<a href="#/external/${suite}/${i+1}">next ›</a>`:''}<h1 style="margin:0 8px" class="mono">${esc(inp.id)}</h1></div>
  <div class="split"><div class="left">${body}<h3>gold</h3><pre class="json">${esc(JSON.stringify(g,null,2))}</pre>
  ${marks.length?`<h3>evidence</h3>${marks.map(([s,e,c,l])=>`<div class="ans gold small quote" data-s="${s}"><b>${esc(l)}</b> [${s}, ${e}) “${esc(inp[longKeys[0]]?.slice(s,Math.min(e,s+300)))}${e-s>300?'…':''}”</div>`).join('')}`:''}</div>
  <div>${longKeys.map((k,j)=>`<div class="doc"><div class="dh"><b>${esc(k)}</b><span class="muted small">${fmt(inp[k].length)} chars</span></div><pre>${renderText(inp[k],j===0?marks.map(m=>[...m.slice(0,3),m[3]+'@'+m[0]]):[])}</pre></div>`).join('')||'<p class="muted">No long context field.</p>'}</div></div>`;
  app.querySelectorAll('.quote[data-s]').forEach(el=>el.onclick=()=>{const t=[...app.querySelectorAll('mark.g')].find(mk=>mk.title.includes('@'+el.dataset.s));if(t){t.scrollIntoView({block:'center'});t.classList.remove('flash');void t.offsetWidth;t.classList.add('flash')}});
}

async function route(){
  const [path,qs]=(location.hash.slice(1)||'/').split('?');const parts=path.split('/').filter(Boolean).map(decodeURIComponent);const params=new URLSearchParams(qs||'');
  nav();
  try{
    if(!parts.length)overview();
    else if(parts[0]==='split')splitView(parts[1]);
    else if(parts[0]==='pkg')await pkgView(parts[1],parts[2],params);
    else if(parts[0]==='runs')runsView();
    else if(parts[0]==='everyday')parts[1]?await everydayItem(parts[1]):everydayView();
    else if(parts[0]==='external')parts[2]!=null?await externalItem(parts[1],parts[2]):externalView(parts[1]);
    else overview();
  }catch(e){app.innerHTML=`<pre class="json">${esc(e.stack||e)}</pre>`;console.error(e)}
}
(async()=>{
  if(typeof DecompressionStream==='undefined'){app.innerHTML='<p>This browser lacks DecompressionStream. Use a current Chrome, Edge, Firefox or Safari.</p>';return}
  IX=await decode('index');$('#built').textContent='built '+IX.built;
  addEventListener('hashchange',route);route();
})();
"""

if __name__ == "__main__":
    main()
