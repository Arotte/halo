"""Fold an attention LoRA adapter (Halo / PEFT, Inkling-2-Mini) into the base release's weights.

    python fold_lora.py --base /models/base/Inkling-2-Mini --adapter /runs/checkpoints/smoke-sft --out /models/merged/smoke

For every adapted linear: W += scale * (B @ A), the product and the sum computed in fp32 and stored in W's own dtype
(bf16 in the release). scale = lora_alpha / r (lora_alpha / sqrt(r) with use_rslora). Adapter module names are the
transformers 5.24+ names (`model.language_model.layers.N.self_attn.q_proj.linear`); the release stores the same tensors
under its own names (`model.llm.layers.N.attn.wq_du.weight`), renames only, no transpose
(transformers/conversion_mapping.py, inkling2_text). Every other tensor and file is copied byte for byte, so the
quantized experts stay as shipped and vLLM loads the result like the release.
"""

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

# transformers name -> release name, inside one layer's attention
RELEASE_NAME = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
}
ADAPTER_KEY = re.compile(
    r"(?:base_model\.model\.)?model\.language_model\.layers\.(\d+)\.self_attn\.(.+?)\.lora_([AB])(?:\.default)?\.weight$"
)


def load_adapter(adapter_dir: Path):
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    for bad in ("use_dora", "rank_pattern", "alpha_pattern"):
        if cfg.get(bad):
            raise ValueError(f"adapter uses {bad}={cfg[bad]!r}; this folder handles plain LoRA only")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs = defaultdict(dict)
    for key, value in tensors.items():
        m = ADAPTER_KEY.match(key)
        if not m:
            raise ValueError(f"unexpected adapter tensor {key}: only text-tower attention LoRA is folded")
        layer, module, which = m.groups()
        if module not in RELEASE_NAME:
            raise ValueError(f"no release name for adapted module {module} ({key})")
        pairs[f"model.llm.layers.{layer}.attn.{RELEASE_NAME[module]}.weight"][which] = value
    for name, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{name}: adapter has {sorted(ab)} only")
    return cfg, scale, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg, scale, pairs = load_adapter(args.adapter)
    index = json.loads((args.base / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    missing = [n for n in pairs if n not in weight_map]
    if missing:
        raise KeyError(f"release has no tensor for {missing[:5]}")
    by_shard = defaultdict(list)
    for name in pairs:
        by_shard[weight_map[name]].append(name)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "scale": scale, "folded": len(pairs), "tensors": {}}
    for item in sorted(args.base.iterdir()):
        if item.is_dir():
            shutil.copytree(item, args.out / item.name, dirs_exist_ok=True)
        elif item.name not in by_shard:
            shutil.copy2(item, args.out / item.name)
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(args.base / shard), "pt") as fh:
            metadata = fh.metadata()
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}
        for name in names:
            w = tensors[name]
            a, b = pairs[name]["A"].to(torch.float32), pairs[name]["B"].to(torch.float32)
            delta = scale * (b @ a)
            if delta.shape != w.shape:
                raise ValueError(f"{name}: B@A is {tuple(delta.shape)}, release tensor is {tuple(w.shape)}")
            new = (w.to(torch.float32) + delta).to(w.dtype)
            report["tensors"][name] = {
                "dtype": str(w.dtype), "shape": list(w.shape),
                "delta_rms": delta.pow(2).mean().sqrt().item(), "weight_rms": w.float().pow(2).mean().sqrt().item(),
                "changed_elements": int((new != w).sum().item()),
            }
            tensors[name] = new
        save_file(tensors, str(args.out / shard), metadata=metadata)
    (args.out / "fold_report.json").write_text(json.dumps(report, indent=1))
    dtypes = sorted({t["dtype"] for t in report["tensors"].values()})
    print(f"folded {len(pairs)} tensors in {len(by_shard)} shards, scale {scale}, dtypes {dtypes}")


if __name__ == "__main__":
    main()
