"""Preselect the planned C1 pairwise and human reading panels, independent of predictions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

def select(split):
    groups=defaultdict(list)
    for s in (split/"catalog.jsonl").read_text().splitlines():
        r=json.loads(s); groups[r["target_tokens"]].append(r["id"])
    def order(seq,salt):
        return sorted(seq,key=lambda i:hashlib.sha256((salt+i).encode()).digest())
    if len(groups)!=4 or min(map(len,groups.values()))<25:
        raise ValueError("The panels require four bins with at least 25 cases each.")
    pairwise=[]; human=[]
    for bi,(size,group) in enumerate(sorted(groups.items())):
        panel=order(group,"two-judge-v1")[:25]
        pairwise+=panel; human+=order(panel,"blind-read-v1")[:8 if bi<2 else 7]
    return {"task":"C1","pairwise_item_ids":order(pairwise,"display-v1"),
            "systems":["M3","M0"],"judge_orders":[["A","B"],["B","A"]],
            "judges":2,"ties_allowed":True,"human_item_ids":order(human,"human-display-v1"),
            "blind_human_order":"assign A/B before presentation; conceal system identity",
            "status":"selected; no answers or judgments collected"}

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split",required=True,type=Path);ap.add_argument("--out",required=True,type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(select(a.split),indent=2)+"\n")
