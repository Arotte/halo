"""Validate the published model inputs against the frozen source text and offline labels."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from ...scoring.contracts import gold_response, score
from .build import BINS, SIZES, TOKENIZER_SHA, packet_text, render_source, rows, digest


def validate(directory, source_manifest, tokenizer):
    if digest(tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("Tokenizer hash mismatch")
    tok = Tokenizer.from_file(str(tokenizer))
    manifest=json.loads((directory/"manifest.json").read_text())
    assert manifest["source_manifest_sha256"] == digest(source_manifest.read_bytes())
    source_rows={r["source_id"]:r for r in rows(source_manifest) if r["split"]==manifest["split"]}
    source_text={key:(source_manifest.parent/r["path"]).read_text() for key,r in source_rows.items()}
    assert all(digest(body.encode())==source_rows[k]["sha256"] for k,body in source_text.items())
    catalog=rows(directory/"catalog.jsonl")
    keys=[r["id"] for r in catalog]
    assert len(set(keys))==len(keys)==manifest["packages"]
    assert len({r["sha256_json"] for r in catalog}) == len(catalog)
    assert manifest["catalog_sha256"]==digest((directory/"catalog.jsonl").read_bytes())
    assert manifest["gold_sha256"]==digest((directory/"private/gold.jsonl").read_bytes())
    answers=rows(directory/"private/gold.jsonl")
    prov=rows(directory/"private/provenance.jsonl")
    assert [x["id"] for x in answers]==[x["id"] for x in prov]==keys
    stats={}; sources=set(); drawn=Counter()
    tasks=Counter(); flags=Counter(); qtypes=Counter()
    total=sum(r["tokens"] for r in catalog)
    for row, labels, origin in zip(catalog,answers,prov):
        raw=gzip.decompress((directory/row["path"]).read_bytes())
        assert digest(raw)==row["sha256_json"]
        item=json.loads(raw)
        assert set(item)=={"id","questions","documents"} and item["id"]==row["id"]
        docs={d["document_id"]:d["text"] for d in item["documents"]}
        assert len(docs)==len(item["documents"]) and all(set(d)=={"document_id","text"} for d in item["documents"])
        assert set(docs)=={d["document_id"] for d in origin["documents"]}
        source_ids=[r["source_id"] for r in origin["documents"]]
        assert len(source_ids)==len(set(source_ids))
        for src in origin["documents"]:
            s=src["source_id"];sources.add(s);drawn[s]+=1
            assert source_rows[s]["filing_date"]>manifest["after_exclusive"]
            assert 0<=src["source_start"]<src["source_end"]<=len(source_text[s])
            assert render_source(source_text[s],src["source_start"],src["source_end"],src["insertions"])==docs[src["document_id"]]
        target=row["target_tokens"]
        n=len(tok.encode(packet_text(item["documents"]),add_special_tokens=False).ids)
        assert n==row["tokens"] and target*.99 <= n <= target,(row["id"],row["tokens"],n)
        st=stats.setdefault(target,{"packages":0,"min":n,"max":n,"clean_risks":0,"clean_override":0,"unknown":0})
        st["packages"]+=1;st["min"]=min(st["min"],n);st["max"]=max(st["max"],n)
        st["clean_risks"]+=labels["clean_risks"];st["clean_override"]+=labels["clean_override"]
        st["unknown"]+=labels["answers"]["C1"]["verdict"]=="not_in_contract"
        assert set(labels["answers"])=={q["task"] for q in item["questions"]}=={"C1","C3","C6","R1","R2"}
        for task,g in labels["answers"].items():
            evs=g if isinstance(g,list) else [g]
            for ev in evs:
                if ev["quote"] is not None:
                    assert docs[ev["document_id"]][ev["start"]:ev["end"]]==ev["quote"]
            assert score(task,gold_response(task,g),g,docs)["score"]==1,(row["id"],task)
            assert score(task,None,g,docs)["score"]==0
            tasks[task]+=1
        assert labels["clean_risks"] == (not labels["answers"]["C3"])
        assert labels["clean_override"] == (labels["answers"]["C6"]["override_id"] is None)
        qtypes[labels["answers"]["C1"]["verdict"]]+=1
        flags.update(g["rule"] for g in labels["answers"]["C3"])
        if labels["canary"]:
            assert labels["answers"]["C1"]["verdict"]=="not_in_contract"
    assert set(source_rows)>=sources
    return {"split":manifest["split"],"packages":len(catalog),"questions":sum(tasks.values()),"examples_per_task":tasks,
            "bins":stats,"package_tokens_total":total,"unique_sources_used":len(sources),
            "C1_counts":qtypes,"C3_flag_counts":flags,"canaries":sum(x["canary"] for x in answers),
            "all_source_excerpts_reconstructed":True,"all_package_token_counts_independently_verified":True,
            "all_ground_truths_accepted":True,"all_missing_predictions_rejected":True}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("data","sources","tokenizer","out"):p.add_argument("--"+n,required=True,type=Path)
    a=p.parse_args()
    out=validate(a.data,a.sources,a.tokenizer)
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(out["split"],out["packages"],out["questions"],"validated")
