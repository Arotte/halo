"""Inspect, verify, refresh, or score the frozen contract evaluation data. Use halo_eval.run for inference.

    python -m halo_eval.dataset check | show | score | fresh
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import sys

from .paths import EVAL_ROOT as ROOT, contracts_dir, corpus_dir
from .scoring.contracts import score

TASKS=("R1","R2","C1","C3","C6")

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def read_item(split,row):
    return json.loads(gzip.decompress((split/row["path"]).read_bytes()))

def check_files():
    paths=ROOT/"SHA256SUMS"
    checked=0
    for line in paths.read_text().splitlines():
        sha,name=line.split("  ",1)
        with (ROOT/name).open("rb") as f:
            h=hashlib.sha256()
            while block:=f.read(1024*1024):
                h.update(block)
        if h.hexdigest()!=sha:
            raise ValueError("Hash mismatch: "+name)
        checked+=1
    print(f"Verified {checked} frozen files.")

def evaluate(split,predictions):
    items=lines(split/"catalog.jsonl")
    expected={(x["id"],t) for x in items for t in TASKS}
    provided={}
    for p in lines(predictions):
        k=(p["id"],p["task"])
        if k not in expected or k in provided:
            raise ValueError("Unknown or repeated prediction: "+str(k))
        provided[k]=p["answer"]
    keys={x["id"]:x for x in lines(split/"private/gold.jsonl")}
    by_task={k:Counter() for k in TASKS}; bins={}
    for row in items:
        item=read_item(split,row)
        docs={d["document_id"]:d["text"] for d in item["documents"]}
        gold=keys[row["id"]]
        for task in TASKS:
            pred=provided.get((row["id"],task))
            result=score(task,pred,gold["answers"][task],docs)
            a=by_task[task]
            a.update(count=1,score_sum=result["score"],invalid_format=int(not result["format_valid"]),
                     bad_quote=int(result["format_valid"] and not result["quotes_valid"]))
            if task=="C3":
                b=bins.setdefault(row["target_tokens"],Counter())
                b.update(tp=result["tp"],fp=result["fp"],fn=result["fn"],items=1,
                         severity_correct=result.get("severity_correct",0),severity_total=result.get("severity_total",0))
                if gold["clean_risks"]:
                    b.update(clean=1,false_flag=int(isinstance(pred,list) and bool(pred)),
                             clean_invalid=int(not result["format_valid"] or not result["quotes_valid"]))
            elif task=="C6" and gold["clean_override"]:
                a.update(clean=1,false_accusation=int(isinstance(pred,dict) and pred.get("override_id") is not None))
            elif task=="C1":
                true_abstain=gold["answers"]["C1"]["verdict"]=="not_in_contract"
                predicted=isinstance(pred,dict) and pred.get("verdict")=="not_in_contract"
                a.update(abstain_tp=int(predicted and true_abstain and result["score"]==1),
                         abstain_predicted=int(predicted),abstain_expected=int(true_abstain))
    for a in by_task.values():
        a["mean_score"]=a["score_sum"]/a["count"]
    for b in bins.values():
        den=2*b["tp"]+b["fp"]+b["fn"]
        b["flag_f1"]=(2*b["tp"]/den) if den else 0.0
        b["false_flag_rate"]=b["false_flag"]/b["clean"] if b["clean"] else None
        b["severity_accuracy"]=b["severity_correct"]/b["severity_total"] if b["severity_total"] else None
    c6=by_task["C6"]
    c6["false_accusation_rate"]=c6["false_accusation"]/c6["clean"] if c6["clean"] else None
    a=by_task["C1"]
    a["abstain_precision"]=a["abstain_tp"]/a["abstain_predicted"] if a["abstain_predicted"] else None
    a["abstain_recall"]=a["abstain_tp"]/a["abstain_expected"] if a["abstain_expected"] else None
    headline=[b["flag_f1"] for size,b in bins.items() if size>=32768]
    return {"supplied":len(provided),"missing":len(expected)-len(provided),"scores":by_task,"C3_by_bin":bins,
            "C3_mean_of_long_bin_micro_F1":sum(headline)/len(headline) if headline else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("check",help="Verify the frozen file hashes, without network access.")
    demo=sub.add_parser("show",help="Print one package's public questions or full model input.")
    demo.add_argument("--id");demo.add_argument("--bin",type=int);demo.add_argument("--full",action="store_true")
    ev=sub.add_parser("score",help="Score a single system and seed against the full chosen split.")
    ev.add_argument("--predictions",required=True,type=Path)
    for cmd in (demo,ev):
        cmd.add_argument("--split",choices=["dev","test","fresh"],default="dev")
    fresh=sub.add_parser("fresh",help="Discover new exhibits and build new packages from them.")
    fresh.add_argument("--since",required=True);fresh.add_argument("--out",required=True,type=Path)
    fresh.add_argument("--cache",required=True,type=Path);fresh.add_argument("--tokenizer",required=True,type=Path)
    fresh.add_argument("--n",type=int,default=120);fresh.add_argument("--seed",type=int,default=20261208)
    args=p.parse_args()
    if args.command=="check":
        check_files();return
    if args.command=="fresh":
        if args.out.exists():
            raise FileExistsError("Use a new output directory.")
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".collecting-",dir=args.out.parent) as tmp:
            stage=Path(tmp)/"fresh"
            src=stage/"corpus"
            subprocess.run([sys.executable,"-m","halo_eval.build.edgar_sources","--fresh","--since",args.since,"--revision","main",
                            "--exclude-manifest",str(corpus_dir()/"edgar_manifest.jsonl"),"--cache",str(args.cache),
                            "--output",str(src)],check=True,cwd=ROOT)
            subprocess.run([sys.executable,"-m","halo_eval.build.contracts.build","--split","fresh","--since",args.since,"--n",str(args.n),
                            "--seed",str(args.seed),"--sources",str(src/"edgar_manifest.jsonl"),"--tokenizer",
                            str(args.tokenizer),"--out",str(stage/"packages")],check=True,cwd=ROOT)
            stage.rename(args.out)
        return
    directory=contracts_dir(split=args.split)
    if args.command=="score":
        print(json.dumps(evaluate(directory,args.predictions),indent=2));return
    for entry in lines(directory/"catalog.jsonl"):
        if (not args.id or args.id==entry["id"]) and (not args.bin or args.bin==entry["target_tokens"]):
            d=read_item(directory,entry)
            print(json.dumps(d if args.full else {"id":d["id"],"tokens":entry["tokens"],"questions":d["questions"]},
                             ensure_ascii=False,indent=2));return
    raise SystemExit("No matching package.")

if __name__=="__main__":
    main()
