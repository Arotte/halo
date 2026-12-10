"""Inkling-2-Mini RLM SFT (t1) on Modal: Halo 1.3.1's image running this checkout's halo/, scripts/ and tests/.

    modal run recipes/rlm/modal_sft.py::prep            # CPU: token lengths, drop rows over 8192, held-out split
    modal run recipes/rlm/modal_sft.py::halo_tests      # CPU: the offline GRPO turn-mask and multi-rank tests
    modal run --detach recipes/rlm/modal_sft.py::train  # 1x H200: probe, then the run sized to the cost cap
    modal run --detach recipes/rlm/modal_sft.py::train --resume   # continue from the last checkpoint

Volumes: halo-models (base weights at /base/Inkling-2-Mini), halo-runs (data at /data/sft-v2, the run at
/checkpoints/t1-sft). Progress is /checkpoints/t1-sft/logs/status.json on halo-runs, committed every two minutes.
"""
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import modal

app = modal.App("t1-sft-mini-rlm")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)

IGNORE = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp",
          "HALO_IN_CONTAINER": "1", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():  # the checkout's code over the image's; inside the container this file sits at /root
    REPO = Path(__file__).resolve().parents[2]
    for part in ("halo", "scripts", "tests", "recipes"):
        image = image.add_local_dir(REPO / part, f"/workspace/{part}", copy=True, ignore=IGNORE)

MODEL = "/models/base/Inkling-2-Mini"
SOURCE = "/runs/data/sft-v2/sft.jsonl"
SPLIT = "/runs/data/sft-v2/t1-split"
RECIPE = "/workspace/recipes/rlm/sft-mini-rlm.yaml"
OUT = "/runs/checkpoints/t1-sft"
LOGS = "/runs/logs/t1-sft"  # outside OUT: Halo refuses a non-empty output_dir unless it resumes
MAX_LENGTH = 8192
EVAL_SHARE = 0.02
SEED = 17
GRAD_ACCUM = 16

# Cost cap for the GPU container: H200 $4.99/h plus 8 cores and 96 GiB, +10%, about $6.75/h, so $15 buys ~2.2 h.
DOLLARS_PER_HOUR = (4.99 + 8 * 0.047 + 96 * 0.008) * 1.10
TRAIN_TIMEOUT_S = 7800
TRAIN_DEADLINE_S = 7500  # the run must end by here; the rest is the final save and the volume commit
PROBE_STEPS = 8


def parsed_args(messages):
    """Tool-call arguments as objects: the template refuses the OpenAI wire form's JSON strings (Halo parses them)."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function") or {})
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                calls.append(dict(c, function=f))
            m["tool_calls"] = calls
        out.append(m)
    return out


@app.function(image=image, cpu=16, memory=32768, volumes={"/models": models, "/runs": runs}, timeout=3600)
def prep():
    """Token length of every row under the chat template, rows over MAX_LENGTH dropped, ~2% of questions held out."""
    import inspect

    from datasets import DatasetDict, load_dataset
    from transformers import AutoTokenizer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset("json", data_files=SOURCE, split="train")

    def length(row):
        ids = tok.apply_chat_template(parsed_args(row["messages"]), tools=row.get("tools"),
                                      reasoning_effort=row.get("reasoning_effort"), tokenize=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return {"n_tokens": len(ids)}

    ds = ds.map(length, num_proc=16)
    lengths = sorted(ds["n_tokens"])
    kept = ds.filter(lambda r: r["n_tokens"] <= MAX_LENGTH, num_proc=16)
    dropped = ds.filter(lambda r: r["n_tokens"] > MAX_LENGTH, num_proc=16)

    # Hold out whole questions, so no prefix of a held-out trace is trained on.
    groups = [s if t else f"chat-{i}" for i, (s, t) in enumerate(zip(kept["source"], kept["task"]))]
    unique = sorted(set(groups))
    held = set(random.Random(SEED).sample(unique, max(1, round(EVAL_SHARE * len(unique)))))
    test_idx = [i for i, g in enumerate(groups) if g in held]
    train_idx = [i for i, g in enumerate(groups) if g not in held]
    split = DatasetDict({"train": kept.select(train_idx), "test": kept.select(test_idx)})
    train_tokens = sum(split["train"]["n_tokens"])
    split = split.remove_columns("n_tokens")
    split.save_to_disk(SPLIT)

    def pct(p):
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))]

    stats = {
        "rows": len(ds), "kept": len(kept), "dropped_over_max_length": len(dropped), "max_length": MAX_LENGTH,
        "dropped_by_task": {t: dropped["task"].count(t) for t in sorted(set(dropped["task"]), key=str)},
        "tokens_all": sum(lengths), "tokens_kept": sum(kept["n_tokens"]), "train_tokens": train_tokens,
        "row_tokens": {"p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "max": lengths[-1],
                       "mean": round(sum(lengths) / len(lengths))},
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "test_groups": len(held), "groups": len(unique),
        "test_by_task": {t: split["test"]["task"].count(t) for t in sorted(set(split["test"]["task"]), key=str)},
        "warmup_steps_annotation": str(inspect.signature(TrainingArguments).parameters["warmup_steps"].annotation),
    }
    Path(f"{SPLIT}-stats.json").write_text(json.dumps(stats, indent=1))
    runs.commit()
    return stats


@app.function(image=image, cpu=8, memory=32768, timeout=1800, volumes={"/runs": runs})
def halo_tests():
    """The masking patch's tests: offline GRPO step normalizer, reference sweep (multi-rank) and the turn mask."""
    os.makedirs(LOGS, exist_ok=True)
    files = ["tests/cpu/grpo/test_offline_grpo_step_normalizer.py", "tests/cpu/grpo/test_offline_grpo_reference_sweep.py",
             "tests/cpu/data/test_offline_grpo_turn_mask.py"]
    env = dict(os.environ, HF_HUB_OFFLINE="0")
    # Modal's sandbox starts the ephemeral port range at 16000, under the test pool's floor of 20000. Widen it if the
    # sandbox allows; otherwise let the pool sit below the range (a quiet one-test-process container).
    sysctl = subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], capture_output=True, text=True)
    plugin = []
    if sysctl.returncode != 0:
        Path("/tmp/port_floor_plugin.py").write_text(
            "import tests.common.ports as p\np.ephemeral_floor = lambda: 32768\n")
        env["PYTHONPATH"] = "/tmp:" + env.get("PYTHONPATH", "")
        plugin = ["-p", "port_floor_plugin"]
    # The turn-mask test reads the release's tokenizer from the HF cache only.
    fetch = subprocess.run(["python", "-c", "from huggingface_hub import snapshot_download; snapshot_download("
                            "'thinkingmachines/Inkling-2-Mini', allow_patterns=['*.json', '*.jinja', '*.txt', '*.model'])"],
                           env=env, capture_output=True, text=True)
    r = subprocess.run(["python", "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *plugin, *files],
                       cwd="/workspace", env=env, capture_output=True, text=True)
    text = (f"sysctl rc={sysctl.returncode} {sysctl.stderr.strip()}\ntokenizer fetch rc={fetch.returncode} "
            f"{fetch.stderr.strip()[-500:]}\n" + r.stdout + r.stderr)
    Path(f"{LOGS}/halo-tests.log").write_text(text)
    runs.commit()
    return {"rc": r.returncode, "summary": text.strip().splitlines()[-1] if text.strip() else "", "tail": text[-4000:]}


def _commit_loop(stop):
    while not stop.wait(120):
        try:
            runs.commit()
        except Exception as e:  # a failed periodic commit must not kill the run; the final commit still raises
            print(f"periodic commit failed: {e}", flush=True)


def _run_sft(overrides, log_path, kill_at):
    """Run Halo's SFT script, timestamping each output line; returns (rc, lines as (elapsed_s, text))."""
    t0 = time.time()
    lines = []
    with open(log_path, "w") as log:
        proc = subprocess.Popen(["python", "scripts/training/sft.py", RECIPE, *overrides], cwd="/workspace",
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        watchdog = threading.Timer(max(1.0, kill_at - time.time()), proc.terminate)
        watchdog.start()
        for line in proc.stdout:
            e = time.time() - t0
            lines.append((e, line.rstrip("\n")))
            log.write(f"[{e:8.1f}] {line}")
            log.flush()
        rc = proc.wait()
        watchdog.cancel()
    return rc, lines


def _floats(lines, key):
    pat = re.compile(rf"'{key}': '?([0-9.eE+-]+)")
    return [(e, float(m.group(1))) for e, t in lines for m in [pat.search(t)] if m]


def _write_status(status):
    Path(f"{LOGS}/status.json").write_text(json.dumps(status, indent=1))


@app.function(image=image, gpu="H200", cpu=8.0, memory=98304, volumes={"/models": models, "/runs": runs},
              timeout=TRAIN_TIMEOUT_S)
def train(resume: bool = False, max_steps: int = 0, budget_s: int = TRAIN_TIMEOUT_S - 150):
    """Probe the step time and size the run to the cap, or take max_steps from an earlier probe (no probe).
    budget_s is the wall time after which the trainer is stopped (a checkpoint every quarter allows a resume)."""
    t0 = time.time()
    os.makedirs(LOGS, exist_ok=True)
    stats = json.loads(Path(f"{SPLIT}-stats.json").read_text())
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    status_path = Path(f"{LOGS}/status.json")
    status = json.loads(status_path.read_text()) if resume and status_path.exists() else {}
    status.update(phase="resume" if resume else "train" if max_steps else "probe", started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_status(status)

    if not resume and not max_steps:
        rc, lines = _run_sft([f"--max_steps={PROBE_STEPS}", "--save_strategy=no", "--eval_strategy=steps",
                              "--eval_steps=1000", "--eval_on_start=true", "--output_dir=/tmp/probe",
                              "--log_decoded_samples=true"], f"{LOGS}/probe.log", t0 + 1800)
        if os.path.isdir("/tmp/probe/log"):
            shutil.copytree("/tmp/probe/log", f"{LOGS}/probe-samples", dirs_exist_ok=True)
        losses = _floats(lines, "loss")
        if rc != 0 or len(losses) < 4:
            status.update(phase="probe_failed", probe_rc=rc, tail=[t for _, t in lines[-40:]])
            _write_status(status)
            stop.set()
            runs.commit()
            return status
        times = [e for e, _ in losses]
        step_s = statistics.median([b - a for a, b in zip(times[2:], times[3:])])
        eval_runtime = _floats(lines, "eval_runtime")
        eval_s = eval_runtime[0][1] if eval_runtime else 0.0
        startup_s = times[0] - step_s
        found = [int(m.group(1).replace(",", "")) for _, t in lines for m in [re.search(r"Num examples = ([\d,]+)", t)] if m]
        packed_rows = found[0] if found else math.ceil(stats["train_tokens"] / MAX_LENGTH / 0.95)
        steps_per_epoch = math.ceil(packed_rows / GRAD_ACCUM)
        avail = TRAIN_DEADLINE_S - (time.time() - t0) - startup_s - 4 * eval_s - 4 * 30 - 240
        max_steps = min(int(avail // step_s), 2 * steps_per_epoch)
        status.update(phase="train", probe_step_s=round(step_s, 1), probe_eval_s=round(eval_s, 1),
                      probe_startup_s=round(startup_s), packed_train_rows=packed_rows,
                      packed_rows_counted=bool(found), steps_per_epoch=steps_per_epoch, max_steps=max_steps,
                      epochs=round(max_steps / steps_per_epoch, 3),
                      projected_train_s=round(startup_s + max_steps * step_s + 4 * eval_s),
                      start_eval_loss=(_floats(lines, "eval_loss") or [(0, None)])[0][1],
                      probe_losses=[v for _, v in losses], probe_s=round(time.time() - t0))
        _write_status(status)
        runs.commit()
        if max_steps < 20:
            status["phase"] = "aborted_too_slow"
            _write_status(status)
            stop.set()
            runs.commit()
            return status
        overrides = [f"--max_steps={max_steps}"]
    elif not resume:
        status.update(max_steps=max_steps, epochs=round(max_steps / status.get("steps_per_epoch", 319), 3))
        _write_status(status)
        overrides = [f"--max_steps={max_steps}"]
    else:
        checkpoints = sorted(Path(OUT).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        overrides = [f"--max_steps={status['max_steps']}", f"--resume_from_checkpoint={checkpoints[-1]}"]
        status["resumed_from"] = str(checkpoints[-1])

    rc, lines = _run_sft(overrides, f"{LOGS}/train{'-resume' if resume else ''}.log", t0 + min(budget_s, TRAIN_TIMEOUT_S - 150))
    losses = _floats(lines, "loss")
    status.update(phase="done" if rc == 0 else "train_failed", train_rc=rc,
                  first_losses=[v for _, v in losses[:5]], last_losses=[v for _, v in losses[-5:]],
                  eval_losses=[v for _, v in _floats(lines, "eval_loss")],
                  num_tokens=(_floats(lines, "num_tokens") or [(0, None)])[-1][1],
                  steps_logged=len(losses), elapsed_s=round(time.time() - t0),
                  dollars=round((time.time() - t0) / 3600 * DOLLARS_PER_HOUR, 2),
                  out_files=sorted(os.listdir(OUT)), tail=[t for _, t in lines[-30:]])
    _write_status(status)
    stop.set()
    runs.commit()
    return status
