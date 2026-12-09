"""Per-token log-probs of held sequences under Halo's Inkling-2-Mini forward, base and with a LoRA adapter.

    python halo_logprobs.py --base /models/base/Inkling-2-Mini --adapter DIR --rows sft.jsonl --n 8 --out OUT.json
"""
import argparse
import json
import random
import time

import torch


def parsed_args(messages):
    """Tool-call arguments as objects (the template refuses the OpenAI wire form's JSON strings; Halo parses them too)."""
    import json as _json
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = dict(c)
                f = dict(c.get("function") or {})
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = _json.loads(f["arguments"]) if f["arguments"].strip() else {}
                c["function"] = f
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
    from halo.models.families.inkling2 import apply_inkling2_patches

    apply_inkling2_patches()
    flex = register_inkling2_relative_flex()
    tok = AutoTokenizer.from_pretrained(args.base)
    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8") if line.strip()]
    random.Random(17).shuffle(rows)
    seqs = []
    for r in rows:
        ids = tok.apply_chat_template(parsed_args(r["messages"]), tools=r.get("tools"), reasoning_effort=r.get("reasoning_effort"),
                                      tokenize=True)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        if len(ids) <= args.max_tokens:
            seqs.append({"source": r.get("source"), "turn": r.get("turn"), "ids": ids})
        if len(seqs) == args.n:
            break
    t = time.time()
    model, impl, errors = None, None, {}
    for candidate in (flex, "sdpa", "eager"):
        try:
            model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16,
                                                                attn_implementation=candidate, device_map="cuda")
            impl = candidate
            break
        except Exception as exc:  # report and fall back
            errors[candidate] = repr(exc)[:400]
    load_s = time.time() - t
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def logprobs(ids):
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            logits = model(input_ids=x).logits[0, :-1].float()
        lp = torch.log_softmax(logits, dim=-1)
        return lp.gather(1, x[0, 1:, None])[:, 0].cpu().tolist()

    for s in seqs:
        s["adapter"] = logprobs(s["ids"])
        with model.disable_adapter():
            s["base"] = logprobs(s["ids"])
    out = {"attn_implementation": impl, "attn_errors": errors, "load_s": round(load_s),
           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "seqs": seqs}
    json.dump(out, open(args.out, "w"))
    diff = [abs(a - b) for s in seqs for a, b in zip(s["adapter"], s["base"])]
    print(f"{len(seqs)} seqs, {sum(len(s['ids']) for s in seqs)} tokens, impl {impl}, "
          f"mean |adapter-base| {sum(diff)/len(diff):.4f}")


if __name__ == "__main__":
    main()
