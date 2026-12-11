"""Smoke test 2: 5 optimizer steps of Halo 1.3.1 LoRA SFT (r16, attention only) on Inkling-2-Mini, one H200.

    modal run modal_smoke/test2_sft.py            # reads halo-runs:/smoke/sft/sft.jsonl (train_data.pick output)

Outputs: halo-runs:/checkpoints/smoke-sft (adapter), /smoke/test2/{config.yaml,train.log,batches/,label_roles.json,test2.json}
"""
from pathlib import Path

import modal

from common import models, runs

app = modal.App("smoke-test2")
HERE = Path(__file__).parent

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp",
          "HALO_IN_CONTAINER": "1", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(HERE / "remote", "/smoke")
    .add_local_python_source("common")
)

LIMIT_S = 30 * 60
MODEL = "/models/base/Inkling-2-Mini"
OUT = "/runs/smoke/test2"

CONFIG = r"""
model_name_or_path: {model}
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'
dataset:
- {data}
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
train_on_completions_only: true
train_on_last_assistant_only: true
assistant_message_template: "<|message_model|>"
test_size: 0.15
dataset_num_proc: 4
packing: true
max_length: {max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 4
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: 1.0e-04
lr_scheduler_type: constant
warmup_steps: 0
max_steps: 5
output_dir: /runs/checkpoints/smoke-sft
save_strategy: steps
save_steps: 5
save_only_model: true
eval_strategy: steps
eval_steps: 1
eval_on_start: true
logging_steps: 1
report_to: none
seed: 17
"""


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


@app.function(image=image, cpu=4, memory=8192, timeout=600)
def prebuild():
    import subprocess
    print(subprocess.run("cd /workspace && git log -1 --oneline 2>/dev/null; python -c 'import halo,torch,transformers;"
                         "print(getattr(halo,\"__version__\",\"?\"),torch.__version__,transformers.__version__)'",
                         shell=True, capture_output=True, text=True).stdout)


@app.function(image=image, gpu="H200", volumes={"/models": models, "/runs": runs}, timeout=LIMIT_S, cpu=8,
              memory=131072)
def run():
    import json, math, os, re, shutil, subprocess, time
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    data = "/runs/smoke/sft/sft.jsonl"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [json.loads(line) for line in open(data, encoding="utf-8") if line.strip()]
    lengths = []
    for r in rows:
        ids = tok.apply_chat_template(parsed_args(r["messages"]), tools=r.get("tools"), reasoning_effort=r.get("reasoning_effort"),
                                      tokenize=True)
        ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        lengths.append(len(ids))
    max_length = int(math.ceil((max(lengths) + 16) / 512) * 512)
    summary = {"gpu": "H200", "rows": len(rows), "row_tokens_max": max(lengths),
               "row_tokens_mean": round(sum(lengths) / len(lengths)), "max_length": max_length}
    print(summary, flush=True)
    cfg = CONFIG.format(model=MODEL, data=data, max_length=max_length)
    Path(OUT, "config.yaml").write_text(cfg)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", DUMP_DIR=f"{OUT}/batches", DUMP_N="2")
    t = time.time()
    with open(f"{OUT}/train.log", "w") as log:
        try:
            rc = subprocess.run(["python", "/smoke/dump_run.py", "/workspace/scripts/training/sft.py", f"{OUT}/config.yaml"],
                                cwd="/workspace", env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=LIMIT_S - (time.time() - t0) - 150).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    summary.update(train_rc=rc, train_wall_s=round(time.time() - t))
    text = Path(OUT, "train.log").read_text(errors="replace")
    summary["losses"] = [float(x) for x in re.findall(r"'loss': '?([0-9.]+)", text)]
    summary["eval_losses"] = [float(x) for x in re.findall(r"'eval_loss': '?([0-9.]+)", text)]
    summary["peak_mem"] = re.findall(r"(?i)peak[^\n]{0,80}GiB", text)[-3:]
    summary["log_tail"] = text[-2500:]
    if os.path.isdir(f"{OUT}/batches"):
        r = subprocess.run(["python", "/smoke/label_roles.py", MODEL, f"{OUT}/batches", f"{OUT}/label_roles.json"],
                           capture_output=True, text=True)
        summary["label_roles_rc"] = r.returncode
        if r.returncode:
            summary["label_roles_err"] = r.stderr[-1500:]
    ckpt = Path("/runs/checkpoints/smoke-sft/checkpoint-5")
    if ckpt.is_dir():  # the adapter at the top of smoke-sft too, where test 3 reads it
        for item in ckpt.iterdir():
            if item.is_file() and (item.name.startswith("adapter_") or item.suffix in (".json", ".jinja")):
                shutil.copy2(item, f"/runs/checkpoints/smoke-sft/{item.name}")
        summary["checkpoint_files"] = sorted(p.name for p in ckpt.iterdir())
    summary["adapter_files"] = sorted(os.listdir("/runs/checkpoints/smoke-sft")) if os.path.isdir("/runs/checkpoints/smoke-sft") else []
    summary["elapsed_s"] = round(time.time() - t0)
    Path(OUT, "test2.json").write_text(json.dumps(summary, indent=1))
    runs.commit()
    return summary


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=1))
