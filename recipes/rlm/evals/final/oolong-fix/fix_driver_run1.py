"""Inside the GPU container: OOLONG (all 70) plus this model's blank MMLU-Pro items, with the reasoning budget.

5-item check first (3 coarse incl. the longest, 2 pairs); if any is blank or fails, exit 4 without the full run.
"""
import argparse, json, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--work", default="/work"); ap.add_argument("--tokenizer-dir", required=True)
ap.add_argument("--blank-mmlu", required=True); ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--url", default="http://localhost:8000"); ap.add_argument("--mock", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.work + "/eval"); sys.path.insert(0, str(Path(__file__).parent))
from budget import TEXT, END, answer, post                       # noqa: E402
from halo_eval.chat import chat_tokens, direct_messages          # noqa: E402
from halo_eval.datasets.external import external_items           # noqa: E402
from halo_eval.models.tokenizer import MiniTokens                # noqa: E402

SEED, TEMPERATURE, TOP_P, EFFORT = 17, 0.6, 0.95, "low"
tokens = MiniTokens(Path(a.tokenizer_dir))
send = post
if a.mock:
    def send(url, body):
        text = tokens.engine.encode("Answer: 3", add_special_tokens=False).ids
        if url.endswith("/completions") and "messages" not in body:
            assert body["prompt"][-1] == TEXT and len(body["prompt"]) + body["max_tokens"] <= 32768
            return {"choices": [{"token_ids": text + [END], "finish_reason": "stop"}]}
        assert body["max_tokens"] >= 4096
        return {"choices": [{"token_ids": [200001, 200008] + [11] * (body["max_tokens"] - 2), "finish_reason": "length",
                "message": {"content": None}}], "usage": {"completion_tokens": body["max_tokens"]},
                "prompt_token_ids": [1] * chat_tokens(tokens, body["messages"])}
blank = set(json.load(open(a.blank_mmlu)))
items = [i for i in external_items(a.work + "/eval") if not i.get("skip_reason")]
pairs = [i for i in items if i["suite"] == "oolong_pairs"]
coarse = [i for i in items if i["suite"] == "oolong_trec_coarse"]
mmlu = [i for i in items if i["id"] in blank]
assert (len(pairs), len(coarse), len(mmlu)) == (20, 50, len(blank))
coarse.sort(key=lambda i: len(i["context"]))
check = [coarse[0], coarse[25], coarse[-1], pairs[0], pairs[1]]
seen = {i["id"] for i in check}
rest = [i for i in pairs + coarse[::-1] + mmlu if i["id"] not in seen]
a.output.mkdir(parents=True, exist_ok=True)
path, lock = a.output / "answers.jsonl", threading.Lock()


def one(it):
    msgs = direct_messages(it)
    raw, rec = answer(msgs, it["max_tokens"], chat_tokens(tokens, msgs), a.url, tokens.engine.decode,
                      SEED, EFFORT, TEMPERATURE, TOP_P, post=send)
    return {"id": it["id"], "suite": it["suite"], "raw": raw, **rec}


def run(batch):
    bad = 0
    with open(path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(64) as pool:
        futs = {pool.submit(one, i): i["id"] for i in batch}
        for f in as_completed(futs):
            try:
                r = f.result()
                bad += not r["raw"].strip()
                fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
            except Exception as exc:
                bad += 1
                print("ERROR", futs[f], repr(exc)[:300], flush=True)
    return bad

bad = run(check)
print("check: 5 items,", bad, "blank or failed", flush=True)
if bad:
    sys.exit(4)
print("full:", len(rest), "items,", run(rest), "blank or failed", flush=True)
