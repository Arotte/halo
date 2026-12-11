import sys,json
from collections import Counter
from pathlib import Path
sys.path.insert(0,"C:/proj/halo-private/recipes/rlm")
from score_e1 import TASKS,WORK,contracts_dir,core_answers,core_summary,lines
E=Path("C:/proj/halo-workdir/evals"); OUT=E/"seed2"
D={("m2",17):E/"e2/m2",("m3",17):E/"e3/m3",("m2",18):OUT/"m2",("m3",18):OUT/"m3"}
root=WORK/"eval"; folder=contracts_dir(root,"dev")
cat=[c for c in lines(folder/"catalog.jsonl") if c["target_tokens"]<=131072]
gold={g["id"]:g for g in lines(folder/"private"/"gold.jsonl")}
arm=lambda k:f"mini-{k[0]}-rlm-s{k[1]}-seed2"
rows={k:lines(d/"traces.jsonl") for k,d in D.items()}
for k,r in rows.items():
    m=json.loads((D[k]/"meta.json").read_text()); print(k,len(r),m["seed"],m["temperature"],m["efforts"],m["limits"])
comp={arm(k):{x["id"]:{"raw":json.dumps(x["answer"],ensure_ascii=False)} for x in r} for k,r in rows.items()}
ev=core_answers(root,folder,cat,list(comp),comp,OUT)
res={}
for k,r in rows.items():
    s=core_summary(ev[arm(k)],cat); t=s["by_task"]
    fa={};ff=[]
    for x in r:
        g=gold[x["package"]];a=x["answer"]
        if x["task"]=="C6" and g["clean_override"] and isinstance(a,dict) and a.get("override_id") is not None: fa[x["id"]]=(x["bin"],a)
        if x["task"]=="C3" and g["clean_risks"] and isinstance(a,list) and a: ff.append(x["id"])
    st=Counter(x["status"] for x in r)
    res[k]=dict(C6_fa=t["C6"]["false_accusations"],clean=t["C6"]["clean"],fa_ids=sorted(fa),C3_ff=t["C3"]["false_flags"],C3_clean=t["C3"]["clean"],ff_ids=ff,headline=s["C3_headline"],overall=sum(x["score"]["score"] for x in r)/len(r),tasks={q:t[q]["mean_score"] for q in TASKS},C3f1=t["C3"]["micro_f1"],R2f1=t["R2"]["micro_f1"],final=st["final"]/len(r),status=dict(st))
    print(k,json.dumps(res[k]))
    for i,(b,a) in fa.items(): print("   FA",i,b,json.dumps(a)[:230],"| GOLD",json.dumps(gold[i[:-3]]["answers"]["C6"])[:150])
    inv=sum(1 for x in r if x["task"]=="C6" and not gold[x["package"]]["clean_override"]); 
    print("   C6 non-clean right",sum(x["score"]["score"]==1 for x in r if x["task"]=="C6" and not gold[x["package"]]["clean_override"]),"/",inv,"clean right",sum(x["score"]["score"]==1 for x in r if x["task"]=="C6" and gold[x["package"]]["clean_override"]))
    for i in ["8f58443ba8e67eb4","1243fb3c3ddfe0c7","b9d140ed555eda2b","b747d6abdd4711b8"]:
        for x in r:
            if x["id"]==i+"/C6": print("   ck",i,json.dumps(x["answer"])[:120],x["score"]["score"])
(OUT/"report.json").write_text(json.dumps({arm(k):v for k,v in res.items()},indent=1))
