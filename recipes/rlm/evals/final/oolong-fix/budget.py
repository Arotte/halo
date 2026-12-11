"""Reasoning budget by two-step forcing. Same for every model; nothing in the prompt changes.

1. Chat request exactly as in the final eval, but max_tokens = the reasoning budget, and vLLM returns the token ids.
2. If it stopped itself, that is the answer. If it was cut off:
   - still reasoning: continue the same tokens with "end reasoning, start answer" appended, for up to the suite's answer limit;
   - already answering: continue the same tokens for the rest of the answer limit.
Prompt + reasoning budget + answer limit must fit in 32,768 tokens, otherwise the budget is lowered for that item.
"""
import json, urllib.request

WINDOW, BUDGET = 32768, 8192
END, MODEL, TEXT, THINK, EOS = 200010, 200001, 200004, 200008, 200006   # Mini tokenizer ids
MODEL_NAME = "thinkingmachines/inkling-2-mini"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def answer(messages, answer_limit, prompt_size, url, decode, seed, effort, temperature, top_p, post=post):
    # Same request seed as the final eval: the Router was given SEED and sent it unchanged.
    budget = min(BUDGET, WINDOW - prompt_size - answer_limit - 16)
    assert budget > 0, prompt_size
    common = {"model": MODEL_NAME, "temperature": temperature, "top_p": top_p, "seed": seed}
    r = post(url + "/v1/chat/completions", {**common, "messages": messages, "max_tokens": budget,
             "chat_template_kwargs": {"reasoning_effort": effort}, "return_token_ids": True})
    c, usage = r["choices"][0], r["usage"]
    ids, prompt = c.get("token_ids"), r.get("prompt_token_ids")
    if not ids or not prompt:
        raise RuntimeError("the server returned no token ids")
    rec = {"prompt_tokens": len(prompt), "prompt_counted": prompt_size, "step1_tokens": usage["completion_tokens"],
           "finish": c["finish_reason"], "budget": budget, "forced": False, "answer_tokens": None}
    if c["finish_reason"] != "length":
        return (c["message"].get("content") or ""), rec
    if TEXT in ids:                                   # cut off inside the answer: finish it
        done = ids[ids.index(TEXT) + 1:]
        more = answer_limit - len(done)
        prefix = ids
    else:                                             # cut off while reasoning: close the block
        rec["forced"], done, more = True, [], answer_limit
        prefix = [t for t in ids if t != EOS]
        while prefix and prefix[-1] in (END, MODEL):
            prefix = prefix[:-1]
        prefix = prefix + [END, MODEL, TEXT]
    if more > 0:
        r2 = post(url + "/v1/completions", {**common, "prompt": prompt + prefix, "max_tokens": more,
                  "stop_token_ids": [END, EOS], "return_token_ids": True})
        c2 = r2["choices"][0]
        if c2.get("token_ids") is None:
            raise RuntimeError("the server returned no token ids")
        done = done + c2["token_ids"]
        rec["finish2"] = c2["finish_reason"]
    for stop in (END, EOS):
        if stop in done:
            done = done[:done.index(stop)]
    rec["answer_tokens"] = len(done)
    return decode(done).strip(), rec
