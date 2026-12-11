"""Run-to-run, causality and batching checks of Halo's Inkling-2-Mini forward, base and with a LoRA adapter.

    python noise_halo.py --base DIR --adapter DIR --rows sft.jsonl --out OUT.json

Same 8 held rows as halo_logprobs.py (seed 17 shuffle, <= 6144 tokens); every row shares a 462-token prefix.
Phases, each base and adapter: bf16 + inkling2_relative_flex (the earlier test's setting), bf16 + eager attention,
fp32 + flex (weights are the bf16 ones upcast, so only the compute precision changes). Every forward is batch size 1
with no padding unless its name says batched.
"""
import argparse
import contextlib
import gc
import json
import random
import time
import traceback

import torch

from halo_logprobs import parsed_args

PREFIX = 462
TRUNCATE = (462, 463, 470, 512, 640, 1024, 1500, 2048, 3000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=15 * 60)
    args = ap.parse_args()
    t_start = time.time()
    from peft import PeftModel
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
        ids = tok.apply_chat_template(parsed_args(r["messages"]), tools=r.get("tools"),
                                      reasoning_effort=r.get("reasoning_effort"), tokenize=True)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        if len(ids) <= 6144:
            seqs.append(ids)
        if len(seqs) == 8:
            break
    assert all(s[:PREFIX] == seqs[0][:PREFIX] for s in seqs), "prefix not shared"
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
    out = {"lengths": [len(s) for s in seqs], "ids": seqs, "prefix": PREFIX, "pad_id": pad_id, "phases": {},
           "errors": {}}

    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation=flex,
                                                        device_map="cuda")
    out["load_s"] = round(time.time() - t)
    out["text_config"] = {k: v for k, v in model.config.get_text_config().to_dict().items()
                          if any(s in k for s in ("expert", "capacity", "moe", "loop", "route", "topk", "top_k",
                                                  "sliding", "rel_", "log_scal", "aux", "norm_topk", "drop"))}
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def lp(ids_batch, attention_mask=None, position_ids=None):
        x = torch.tensor(ids_batch, device="cuda")
        kw = {}
        if attention_mask is not None:
            kw["attention_mask"] = torch.tensor(attention_mask, device="cuda")
        if position_ids is not None:
            kw["position_ids"] = torch.tensor(position_ids, device="cuda")
        with torch.no_grad():
            logits = model(input_ids=x, **kw).logits[:, :-1].float()
        res = torch.log_softmax(logits, dim=-1).gather(2, x[:, 1:, None])[..., 0].cpu()
        del logits
        return res

    def one(ids):
        return lp([ids])[0].tolist()

    def batched(a, b, side, positions):
        n = max(len(a), len(b))
        ids, mask, pos = [], [], []
        for s in (a, b):
            p = n - len(s)
            if side == "right":
                ids.append(s + [pad_id] * p)
                mask.append([1] * len(s) + [0] * p)
                pos.append(list(range(len(s))) + [0] * p)
            else:
                ids.append([pad_id] * p + s)
                mask.append([0] * p + [1] * len(s))
                pos.append([0] * p + list(range(len(s))))
        res = lp(ids, mask, pos if positions else None)
        got = []
        for k, s in enumerate((a, b)):
            p = n - len(s)
            # log-prob of token j+1 sits at column j (right) or p+j (left)
            got.append(res[k, :len(s) - 1].tolist() if side == "right" else res[k, p:p + len(s) - 1].tolist())
        return got

    def phase(name, full):
        ph = {}
        for tag in ("base", "adapter"):
            if time.time() - t_start > args.budget_s:
                out["errors"][f"{name}/{tag}"] = "skipped: time budget"
                continue
            r = {}
            t0 = time.time()
            ctx = model.disable_adapter() if tag == "base" else contextlib.nullcontext()
            with ctx, torch.no_grad():
                r["prefix"] = one(seqs[0][:PREFIX])
                r["prefix_again"] = one(seqs[0][:PREFIX])
                r["rows"] = [one(s) for s in (seqs if full else seqs[5:8])]
                r["row_ids"] = list(range(8)) if full else [5, 6, 7]
                r["rowA_again"] = one(seqs[5])
                if full:
                    r["trunc"] = {str(L): one(seqs[0][:L]) for L in TRUNCATE}
                    for side in ("right", "left"):
                        for positions in (False, True):
                            key = f"batched_{side}_{'pos' if positions else 'nopos'}"
                            try:
                                r[key] = batched(seqs[5], seqs[7], side, positions)
                            except Exception as exc:
                                out["errors"][f"{name}/{tag}/{key}"] = repr(exc)[:300]
            r["seconds"] = round(time.time() - t0, 1)
            ph[tag] = r
            print(name, tag, r["seconds"], "s", flush=True)
        out["phases"][name] = ph
        json.dump(out, open(args.out, "w"))

    phase("bf16_flex", full=True)
    # eager attention on the same weights
    try:
        model.base_model.model.set_attn_implementation("eager")
        out["eager_impl"] = model.base_model.model.config.get_text_config()._attn_implementation
        phase("bf16_eager", full=False)
    except Exception:
        out["errors"]["bf16_eager"] = traceback.format_exc()[-1500:]
    # fp32 compute, flex
    try:
        model.base_model.model.set_attn_implementation(flex)
        gc.collect()
        torch.cuda.empty_cache()
        model.float()
        out["fp32_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
        phase("fp32_flex", full=True)
    except Exception:
        out["errors"]["fp32_flex"] = traceback.format_exc()[-1500:]
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    out["wall_s"] = round(time.time() - t_start)
    json.dump(out, open(args.out, "w"))
    print("done", out["wall_s"], "s; errors:", list(out["errors"]), flush=True)


if __name__ == "__main__":
    main()
