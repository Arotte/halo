import sys,json,gzip,sqlite3,collections
E="C:/proj/halo-competition/halo-private-work/eval"; sys.path.insert(0,E)
from pathlib import Path
from halo_eval.datasets.external import external_items,_rows
from halo_eval.chat import direct_messages,chat_tokens
from halo_eval.models.tokenizer import MiniTokens
t=MiniTokens(Path("C:/proj/halo-competition/mini-tokenizer"))
its=[i for i in external_items(E) if i["suite"].startswith("oolong")]
p=[(i["suite"],chat_tokens(t,direct_messages(i)),i["context"].count("\n")) for i in its]
print(sorted(x[1:] for x in p if x[0]!="oolong_pairs")); print(sorted(x[1:] for x in p if x[0]=="oolong_pairs"))
print("gold pair tokens",sorted(t.count("\n".join(g["pairs"])) for g in _rows(E,"oolong_pairs","gold")))
print(collections.Counter(g["answer_type"] for g in _rows(E,"oolong_trec_coarse","gold")))
for s in ("<|end_message|>","<|message_model|>","<|content_text|>","<|content_thinking|>","<|content_model_end_sampling|>"): print(s,t.engine.token_to_id(s))
