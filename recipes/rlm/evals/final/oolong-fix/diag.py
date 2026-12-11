import sqlite3,gzip,json,sys,collections,statistics as st
sys.path.insert(0,"C:/proj/halo-competition/halo-private-work/eval")
from halo_eval.datasets.external import external_items
from halo_eval.chat import direct_messages
by={}
for i in external_items("C:/proj/halo-competition/halo-private-work/eval"):
    if not i.get("skip_reason"): by[json.dumps(direct_messages(i),sort_keys=True)]=i
U=lambda b: json.loads(gzip.decompress(b))
out={}
for m in ("base","m2","m3"):
    c=sqlite3.connect(f"ledgers/{m}.sqlite"); g=collections.defaultdict(list)
    for role,state,req,ans,err in c.execute("select role,state,request,answer,error from calls"):
        r=U(req); it=by.get(json.dumps(r["messages"],sort_keys=True))
        if it is None: continue
        a=U(ans) if ans else {}
        g[it["suite"]].append((it,r,a,state,err))
    print("==",m, collections.Counter(x[0] for x in c.execute("select state from calls")))
    for s,v in sorted(g.items()):
        blank=[x for x in v if not (x[2].get("message",{}).get("content") or "").strip()]
        f=collections.Counter((x[2].get("finish"),) for x in blank)
        ct=[x[2]["usage"].get("completion_tokens",0) for x in v if x[2]]
        okct=[x[2]["usage"].get("completion_tokens",0) for x in v if x[2] and x not in blank]
        pt=[x[2]["usage"].get("prompt_tokens",0) for x in v if x[2]]
        rs=[len(x[2].get("message",{}).get("_reasoning","")) for x in blank]
        print(s,len(v),"max_tok",{x[1]["max_tokens"] for x in v},"blank",len(blank),dict(f),"blank compl",[min(y:=[x[2]["usage"]["completion_tokens"] for x in blank]),max(y)] if blank else None,"ok p50/p90/max",(sorted(okct)[len(okct)//2],sorted(okct)[int(.9*len(okct))],max(okct)) if okct else None,"prompt",min(pt),max(pt),"reas chars blank",(min(rs),st.median(rs),max(rs)) if rs else None)
    if m=="m2":
        x=g["oolong_trec_coarse"]; print({k:v for k,v in x[0][1].items() if k!="messages"}); print(x[0][1]["messages"][1]["content"][:300],"....",x[0][1]["messages"][1]["content"][-500:])
        for y in x[:6]+g["oolong_pairs"][:2]: print("-----",y[2].get("finish"),y[2]["usage"],y[2]["message"].get("_reasoning","")[:300],"…",y[2]["message"].get("_reasoning","")[-300:],"|| ANS",y[2]["message"]["content"][:100])
