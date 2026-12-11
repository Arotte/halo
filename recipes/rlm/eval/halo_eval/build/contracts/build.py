"""Build byte-reproducible, token-measured contract packages from real filed exhibits."""
import argparse
import bisect
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile

from tokenizers import Tokenizer

from ...scoring.contracts import SCHEMAS
from .tasks import make_tasks

TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
CUTOFF = "2026-11-20"
BINS = (8192, 32768, 131072, 524288)
SIZES = {"dev": [27, 27, 26], "test": [40]*4, "fresh": [30]*4}
DEFAULT_SEED = 20261208

def digest(data):
    return hashlib.sha256(data).hexdigest()

def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",",":"))+"\n").encode()

def stable_seed(*values):
    return int(digest(json_bytes(values))[:16], 16)

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

def packet_text(documents):
    return "\n\n".join(f'[Document {d["document_id"]}]\n{d["text"]}' for d in documents)

def load_sources(manifest, split, after, tok):
    sources = []
    for row in rows(manifest):
        if row["split"] != split or row["filing_date"] <= after or not row["eligible"]:
            continue
        body = (manifest.parent / row["path"]).read_bytes()
        if digest(body) != row["sha256"]:
            raise ValueError("Source hash mismatch for "+row["source_id"])
        text = body.decode()
        # Bounded blocks let us budget a document without tokenizing its full text per case.
        points = [0]
        while len(text) - points[-1] > 3400:
            lo = points[-1]+2050
            m = re.search(r"\n\s*\n|(?<=[.!?])\s+", text[lo:lo+1300])
            points.append(lo + m.end() if m else lo + 650)
        points.append(len(text))
        count = [0]
        for a,b in zip(points, points[1:]):
            count.append(count[-1] + len(tok.encode(text[a:b], add_special_tokens=False).ids))
        if count[-1] < 450:
            continue
        sources.append({"id":row["source_id"],"body":text,"points":points,"count":count,
                        "cik":row["cik"], "date":row["filing_date"]})
    return sorted(sources,key=lambda x:x["id"])

def source_slice(doc, budget, rng):
    # A continuous excerpt with original source offsets; never loop or duplicate filler.
    pts, counts = doc["points"], doc["count"]
    window = min(budget, counts[-1])
    maximum = max(0, bisect.bisect_right(counts, counts[-1]-window) - 1)
    i = rng.randint(0, maximum)
    j = min(len(pts)-1, bisect.bisect_left(counts, counts[i]+window, lo=i+1))
    start, stop = pts[i], pts[j]
    estimate = counts[j]-counts[i]
    if estimate > window+12:
        # Close the extract at a word boundary. Boundary corrections happen before planting.
        ratio = window / estimate
        cut = start + max(1,round((stop-start)*ratio))
        boundary = re.search(r"\s", doc["body"][cut:min(cut+100,stop)])
        stop = cut+(boundary.start() if boundary else 0)
        estimate = max(1,int(estimate*(stop-start)/max(1,pts[j]-start)))
    return start,stop,estimate

def insertion_points(text, count, rng):
    # Avoid breaking words or inserting clauses in the middle of sentences.
    boundaries=[m.end() for m in re.finditer(r"\n\s*\n|(?<=[.!?])\s+",text)]
    points=[0]+boundaries+[len(text)]
    return sorted(rng.choices(points,k=count))

def prepare_sources(sources, ids, target, rng):
    ranked = rng.sample(sources,len(sources))
    wanted = len(ids)
    if len(ranked) < wanted:
        raise ValueError(f"Need at least {wanted} independent contract sources. Found {len(ranked)}.")
    chosen = ranked[:wanted]
    available = sum(s["count"][-1] for s in chosen)
    for s in ranked[wanted:]:
        if available >= target*1.07:
            break
        chosen.append(s)
        available += s["count"][-1]
    if available < target:
        raise ValueError(f"Need {target:,} source tokens, found {available:,} unique tokens within the split.")
    # Material in every active document, then allocate proportionally to the actual source lengths.
    floors = [min(280,s["count"][-1]) for s in chosen]
    room = sum(s["count"][-1]-m for m,s in zip(floors,chosen))
    return [(s, int(lo+ (target-sum(floors))*(s["count"][-1]-lo)/max(room,1)))
            for s,lo in zip(chosen,floors)]

def render_source(source, start, end, inserts):
    text = source[start:end]
    out, previous = [], 0
    for pos, addition in inserts:
        out.extend((text[previous:pos], addition))
        previous = pos
    return "".join(out) + text[previous:]


def adjust_boundary(tok, documents, provenance, pool, target):
    # Preserve every planted clause. Only the extent of an authentic background excerpt changes.
    by_id = {s["id"]:s["body"] for s in pool}
    by_doc = {d["document_id"]:d for d in documents}
    for _ in range(12):
        n = len(tok.encode(packet_text(documents), add_special_tokens=False).ids)
        if target*.99 <= n <= target:
            return n
        delta = round(target*.995)-n
        if delta < 0:
            prov = max(provenance, key=lambda x:x["source_end"]-x["source_start"])
            source=by_id[prov["source_id"]]
            a,b=prov["source_start"],prov["source_end"]
            offsets=tok.encode(source[a:b],add_special_tokens=False).offsets
            next_end=a+offsets[max(0,len(offsets)+delta-1)][1]
            prov["insertions"]=[(min(pos,next_end-a),t) for pos,t in prov["insertions"]]
            prov["source_end"]=next_end
        else:
            prov=max(provenance,key=lambda x:max(x["source_start"],len(by_id[x["source_id"]])-x["source_end"]))
            source=by_id[prov["source_id"]]
            a,b=prov["source_start"],prov["source_end"]
            if len(source)-b>=a:
                offsets=tok.encode(source[b:min(len(source),b+delta*18+200)],add_special_tokens=False).offsets
                prov["source_end"]=b+offsets[min(len(offsets),delta)-1][1]
            else:
                low=max(0,a-delta*18-200)
                offsets=tok.encode(source[low:a],add_special_tokens=False).offsets
                new=low+offsets[max(0,len(offsets)-delta)][0]
                prov["insertions"]=[(pos+a-new,t) for pos,t in prov["insertions"]]
                prov["source_start"]=new
        by_doc[prov["document_id"]]["text"]=render_source(source,prov["source_start"],prov["source_end"],prov["insertions"])
    raise ValueError(f"Could not close the final source excerpt at the requested bin {target}.")


def _locate_gold(out, docs):
    for answer in out.values():
        for ev in answer if isinstance(answer,list) else [answer]:
            if ev.get("quote") is None:
                continue
            text = docs[ev["document_id"]]
            quote = ev["quote"]
            if text.count(quote) != 1:
                raise ValueError("Ambiguous or absent operative quote")
            ev["start"] = text.index(quote)
            ev["end"] = ev["start"]+len(quote)

def build_one(tok, source_pool, target, seed, index, clean_risks, clean_override, verdict, canary):
    rng = random.Random(seed)
    ids, inserts, questions, gold, rules = make_tasks(seed,index,clean_risks,clean_override,verdict,canary)
    insertion_text = {doc:["\n\n"+title+"\n"+body+"\n\n" for title,body in values] for doc,values in inserts.items()}
    inserted = sum(len(tok.encode(t,add_special_tokens=False).ids) for values in insertion_text.values() for t in values)
    budget = target-inserted-20*len(ids)
    # Fix the assignment and RNG stream for each candidate length. The target range is
    # [99%,100%], measured using the full assembled document with Mini's tokenizer.
    for attempt in range(6):
        rng = random.Random(seed ^ 739379)
        selected=prepare_sources(source_pool,ids,budget,rng)
        extras=rng.sample([f"{a}-{n:03d}" for a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for n in range(101,990)
                           if f"{a}-{n:03d}" not in ids], len(selected)-len(ids))
        all_ids=ids+extras
        documents=[]
        provenance=[]
        for doc_id,(s,doc_budget) in zip(all_ids,selected):
            a,b,_=source_slice(s,doc_budget,rng)
            text=s["body"][a:b]
            additions=list(insertion_text.get(doc_id,[]))
            rng.shuffle(additions)
            offsets=insertion_points(text,len(additions),rng)
            body=[]; cursor=0
            for pos, addition in zip(offsets,additions):
                body.extend([text[cursor:pos],addition])
                cursor=pos
            body.append(text[cursor:])
            documents.append({"document_id":doc_id, "text":"".join(body)})
            provenance.append({"document_id":doc_id,"source_id":s["id"],"source_start":a,
                               "source_end":b,"insertions":list(zip(offsets,additions))})
        rng.shuffle(documents)
        # Tokenize documents independently to keep memory bounded even at 512k.
        # Verify boundary additivity on the final rendered text recomputed by validate().
        n=sum(len(tok.encode(f'[Document {d["document_id"]}]\n'+d["text"]+("\n\n" if i+1<len(documents) else ""),
                             add_special_tokens=False).ids) for i,d in enumerate(documents))
        if target*.99 <= n <= target:
            break
        budget = max(1000,round(budget*(target*.996-inserted)/max(1,n-inserted)))
    else:
        n=adjust_boundary(tok,documents,provenance,source_pool,target)
    _locate_gold(gold,{d["document_id"]:d["text"] for d in documents})
    qlist=[{"task":k,"question":v,"response_schema":SCHEMAS[k],
            **({"playbook":rules} if k=="C3" else {})} for k,v in questions.items()]
    return {"documents":documents,"questions":qlist},gold,provenance,n

def run(args):
    if digest(args.tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("Incorrect Mini tokenizer hash.")
    if args.out.exists():
        raise FileExistsError("Please use a new output directory: "+str(args.out))
    tok=Tokenizer.from_file(str(args.tokenizer))
    manifest=rows(args.sources)
    ids_by_split={s:{r["source_id"] for r in manifest if r["split"]==s} for s in SIZES}
    if any(ids_by_split[a]&ids_by_split[b] for a in SIZES for b in SIZES if a!=b):
        raise ValueError("Source split overlap")
    counts=list(SIZES[args.split])
    if args.n:
        if args.n < len(counts):
            raise ValueError("--n must include every bin in this split")
        counts=[args.n//len(counts)+(i<args.n%len(counts)) for i in range(len(counts))]
    date.fromisoformat(args.since)
    after=max(args.since,CUTOFF)
    eligible=sorted((r["source_id"],r["sha256"]) for r in manifest if r["split"]==args.split and
                    r["eligible"] and r["filing_date"]>after)
    corpus_key=digest(json_bytes(eligible))
    pool=load_sources(args.sources,args.split,after,tok)
    if not pool:
        raise ValueError("No eligible sources in selected split after "+after)
    print(args.split, "eligible sources",len(pool),"total source tokens",sum(s["count"][-1] for s in pool),flush=True)
    args.out.mkdir(parents=True)
    labels=[]; catalog=[]; origins=[]
    for bi,size in enumerate(counts):
        target=BINS[bi]
        # Similar rates for each dimension without making one task a perfect predictor of the other.
        schedule=random.Random(stable_seed(args.seed,args.split,corpus_key,bi))
        order=schedule.sample(range(size),size)
        clean_n=round(size/3)
        clean_r=set(order[:clean_n])
        clean_c=set(schedule.sample(range(size),clean_n))
        verdicts=(["yes","no","not_in_contract"]*((size+2)//3))[:size]
        schedule.shuffle(verdicts)
        unknown=[i for i,v in enumerate(verdicts) if v=="not_in_contract"]
        canaries=set(unknown[:2 if bi==0 else 1]) if args.split!="dev" else set()
        for idx in range(size):
            seed=stable_seed(args.seed,args.split,corpus_key,target,idx)
            uid=digest(json_bytes([args.split,target,seed]))[:16]
            data,gold,prov,n=build_one(tok,pool,target,seed,idx,idx in clean_r,idx in clean_c,verdicts[idx],idx in canaries)
            raw=json_bytes({"id":uid,**data})
            dest="inputs/"+uid+".json.gz"
            store(args.out/dest,gzip.compress(raw,compresslevel=4,mtime=0))
            catalog.append({"id":uid,"path":dest,"target_tokens":target,"tokens":n,"sha256_json":digest(raw)})
            labels.append({"id":uid,"answers":gold,"canary":idx in canaries,"clean_risks":idx in clean_r,"clean_override":idx in clean_c})
            origins.append({"id":uid,"documents":prov})
        print(args.split,target,size,"packages built",flush=True)
    store(args.out/"catalog.jsonl",b"".join(map(json_bytes,catalog)))
    store(args.out/"private"/"gold.jsonl",b"".join(map(json_bytes,labels)))
    store(args.out/"private"/"provenance.jsonl",b"".join(map(json_bytes,origins)))
    store(args.out/"manifest.json",json_bytes({"split":args.split,"seed":args.seed,"after_exclusive":after,
        "eligible_corpus_sha256":corpus_key,"packages":len(catalog),"questions":5*len(catalog),"source_manifest_sha256":digest(args.sources.read_bytes()),
        "tokenizer_sha256":TOKENIZER_SHA,"catalog_sha256":digest((args.out/"catalog.jsonl").read_bytes()),
        "gold_sha256":digest((args.out/"private"/"gold.jsonl").read_bytes())}))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources",type=Path,required=True);ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=SIZES,required=True)
    ap.add_argument("--since",default=CUTOFF);ap.add_argument("--seed",type=int,default=DEFAULT_SEED)
    ap.add_argument("--n",type=int)
    args=ap.parse_args()
    destination=args.out
    if destination.exists():
        raise FileExistsError("Please use a new output directory: "+str(destination))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-",dir=destination.parent) as tmp:
        args.out=Path(tmp)/"split"
        run(args)
        args.out.rename(destination)
if __name__=="__main__":
    main()
