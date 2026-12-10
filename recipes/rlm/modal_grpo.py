"""Inkling-2-Mini RLM offline GRPO, round 1 (t2) on Modal: Halo 1.3.1's image running this checkout's halo/ and scripts/.

    modal run recipes/rlm/modal_grpo.py::prep_main       # CPU: split, token lengths, turn-mask check, length caps
                                                         # (--source/--split-dir: a dry run on other groups)
    modal run --detach recipes/rlm/modal_grpo.py::train_main  # 1x H200: probe, then the run sized to the cost cap

Volumes: halo-models (M1 at /merged/M1), halo-runs (groups at /data/grpo-r1/grpo.jsonl, the run at
/checkpoints/t2-grpo-r1, logs and status.json at /logs/t2-grpo-r1, committed every two minutes).
"""
import importlib.util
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

app = modal.App("t2-grpo-r1-mini-rlm")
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
if modal.is_local():
    REPO = Path(__file__).resolve().parents[2]
    for part in ("halo", "scripts", "recipes"):
        image = image.add_local_dir(REPO / part, f"/workspace/{part}", copy=True, ignore=IGNORE)

MODEL = "/models/merged/M1"
SOURCE = "/runs/data/grpo-r1/grpo.jsonl"
SPLIT = "/runs/data/grpo-r1/r1-split"
RECIPE = "/workspace/recipes/rlm/grpo-offline-r1.yaml"
OUT = "/runs/checkpoints/t2-grpo-r1"
LOGS = "/runs/logs/t2-grpo-r1"
SEED = 17
TEST_GROUPS = 6  # the script needs a test split; eval is off, so it only holds out a handful of groups
GRAD_ACCUM = 16
COVER = 0.95
COMPLETION_CEILING = 16384  # what one H200 is trusted to hold for one row (vLLM served the samples at 16384)

# H200 $4.99/h plus 8 cores and 96 GiB, +10%: about $6.75/h. $18 buys ~2.67 h for probe, run and save.
DOLLARS_PER_HOUR = (4.99 + 8 * 0.047 + 96 * 0.008) * 1.10
CAP_DOLLARS = 17.3  # $18 for training less the ~$0.7 dry-run probe on base groups
TRAIN_TIMEOUT_S = int(CAP_DOLLARS / DOLLARS_PER_HOUR * 3600) - 300
TRAIN_DEADLINE_S = TRAIN_TIMEOUT_S - 420  # the run must end by here; the rest is the final save and the commit
PROBE_STEPS = 6


def _halo_render():
    """The offline GRPO script's row renderer (scripts/ is no package)."""
    spec = importlib.util.spec_from_file_location("offline_grpo_script", "/workspace/scripts/training/grpo/offline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render_offline_grpo_row


def _pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


@app.function(image=image, cpu=16, memory=65536, volumes={"/models": models, "/runs": runs}, timeout=3600)
def prep(source: str = SOURCE, split_dir: str = SPLIT):
    """Split off TEST_GROUPS groups; measure every prompt and completion with the training path's own renderer and
    tokenizer; check the turn mask (tool turns 0); pick the prompt cap and the completion cap that covers COVER."""
    from datasets import DatasetDict, load_dataset
    from transformers import AutoTokenizer

    from halo.data.collators.offline_grpo import COMPLETION_ASSISTANT_SPANS_COLUMN
    from halo.data.pipeline.prompt_completion import completion_loss_masks, tokenize_prompt_completions

    render_row = _halo_render()
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = frozenset({tok.eos_token_id})
    ds = load_dataset("json", data_files=source, split="train")
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    split = DatasetDict({"train": ds.select(sorted(idx[TEST_GROUPS:])), "test": ds.select(sorted(idx[:TEST_GROUPS]))})
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)
    split.save_to_disk(split_dir)

    def measure(row):
        rendered = render_row(dict(row), tok, tools_field="tools", reasoning_effort_field="reasoning_effort")
        prompt_ids, completion_ids = tokenize_prompt_completions(
            rendered["prompt"], rendered["completions"], tok, max_prompt_length=None, max_completion_length=None,
            truncation_mode="keep_end", joint_boundary=False, eos_token_ids=eos)
        masks = completion_loss_masks(rendered["completions"], rendered[COMPLETION_ASSISTANT_SPANS_COLUMN],
                                      completion_ids, tok, max_completion_length=None)
        return {"prompt_len": len(prompt_ids), "completion_lens": [len(c) for c in completion_ids],
                "trained_tokens": [sum(m) for m in masks]}

    measured = split["train"].map(measure, num_proc=16, remove_columns=split["train"].column_names)
    prompt_lens = measured["prompt_len"]
    comp = [n for row in measured["completion_lens"] for n in row]
    trained = [n for row in measured["trained_tokens"] for n in row]

    # The turn mask on one multi-turn completion, token by token: every tool-turn token must be 0.
    row = dict(split["train"][0])
    rendered = render_row(dict(row), tok, tools_field="tools", reasoning_effort_field="reasoning_effort")
    _, completion_ids = tokenize_prompt_completions(rendered["prompt"], rendered["completions"][:1], tok,
                                                    max_prompt_length=None, max_completion_length=None,
                                                    truncation_mode="keep_end", joint_boundary=False, eos_token_ids=eos)
    mask = completion_loss_masks(rendered["completions"][:1], rendered[COMPLETION_ASSISTANT_SPANS_COLUMN][:1],
                                 completion_ids, tok, max_completion_length=None)[0]
    pieces = tok.convert_ids_to_tokens(completion_ids[0])
    tool_tokens, tool_trained, role = 0, 0, None
    for piece, m in zip(pieces, mask, strict=True):
        if piece.startswith("<|message_"):
            role = piece
        if role == "<|message_tool|>" or (role or "").startswith("<|message_tool|>"):
            tool_tokens += 1
            tool_trained += m
    tool_names = [p for p in pieces if p.startswith("<|message_tool")]
    sample = {"completion_tokens": len(mask), "trained": sum(mask), "trained_fraction": round(sum(mask) / len(mask), 4),
              "tool_turn_tokens": tool_tokens, "tool_turn_tokens_trained": tool_trained,
              "tool_turns": len(tool_names),
              "first_tokens": [(p, m) for p, m in zip(pieces[:60], mask[:60])]}

    covered = _pct(comp, COVER)
    max_completion = min(COMPLETION_CEILING, int(math.ceil(covered / 256) * 256))
    max_prompt = int(math.ceil(max(prompt_lens) / 64) * 64)
    stats = {
        "groups": len(ds), "train_groups": len(split["train"]), "test_groups": len(split["test"]),
        "completions": len(comp), "train_rows": len(comp),
        "prompt_tokens": {"p50": _pct(prompt_lens, 0.5), "max": max(prompt_lens)},
        "completion_tokens": {"p50": _pct(comp, 0.5), "p90": _pct(comp, 0.9), "p95": _pct(comp, 0.95),
                              "p99": _pct(comp, 0.99), "max": max(comp), "mean": round(sum(comp) / len(comp))},
        "trained_fraction_all": round(sum(trained) / sum(comp), 4),
        "max_prompt_length": max_prompt, "max_completion_length": max_completion,
        "covered_by_cap": round(sum(n <= max_completion for n in comp) / len(comp), 4),
        "row_tokens_total": sum(min(n, max_completion) for n in comp) + len(comp) * _pct(prompt_lens, 0.5),
        "mask_sample": sample,
    }
    Path(f"{split_dir}-stats.json").write_text(json.dumps(stats, indent=1))
    runs.commit()
    return stats


def _commit_loop(stop):
    while not stop.wait(120):
        try:
            runs.commit()
        except Exception as e:  # a failed periodic commit must not kill the run; the final commit still raises
            print(f"periodic commit failed: {e}", flush=True)


def _run(overrides, log_path, kill_at):
    """Run Halo's offline GRPO script, timestamping each output line; returns (rc, lines as (elapsed_s, text))."""
    t0 = time.time()
    lines = []
    with open(log_path, "w") as log:
        proc = subprocess.Popen(["python", "scripts/training/grpo/offline.py", RECIPE, *overrides], cwd="/workspace",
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
    pat = re.compile(rf"'{re.escape(key)}': '?([0-9.eE+-]+|nan)")
    return [(e, float(m.group(1))) for e, t in lines for m in [pat.search(t)] if m]


def _write_status(status):
    Path(f"{LOGS}/status.json").write_text(json.dumps(status, indent=1))


METRICS = ["loss", "grad_norm", "learning_rate", "positive/logps_mean", "negative/logps_mean",
           "positive/pg_objective_mean", "negative/pg_objective_mean", "num_tokens"]


@app.function(image=image, gpu="H200", cpu=8.0, memory=98304, volumes={"/models": models, "/runs": runs},
              timeout=TRAIN_TIMEOUT_S)
def train(max_steps: int = 0, probe_only: bool = False):
    """Probe the step time and size the run to the cap (or take max_steps from an earlier probe), then train;
    probe_only stops after the probe (a dry run of the setup)."""
    t0 = time.time()
    os.makedirs(LOGS, exist_ok=True)
    stats = json.loads(Path(f"{SPLIT}-stats.json").read_text())
    caps = [f"--max_prompt_length={stats['max_prompt_length']}",
            f"--max_completion_length={stats['max_completion_length']}"]
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    status = {"phase": "train" if max_steps else "probe", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "caps": caps, "lr": 5e-5, "dollars_per_hour": round(DOLLARS_PER_HOUR, 3)}
    _write_status(status)

    if not max_steps:
        rc, lines = _run([*caps, f"--max_steps={PROBE_STEPS}", "--save_strategy=no", "--output_dir=/tmp/probe",
                          "--log_level=info"], f"{LOGS}/probe.log", t0 + 2400)
        losses = _floats(lines, "loss")
        if rc != 0 or len(losses) < 4:
            status.update(phase="probe_failed", probe_rc=rc, tail=[t for _, t in lines[-60:]])
            _write_status(status)
            stop.set()
            runs.commit()
            return status
        times = [e for e, _ in losses]
        step_s = statistics.median([b - a for a, b in zip(times[1:], times[2:])])
        startup_s = times[0] - step_s
        found = [int(m.group(1).replace(",", "")) for _, t in lines for m in [re.search(r"Num examples = ([\d,]+)", t)] if m]
        rows = found[0] if found else stats["train_rows"]
        steps_per_epoch = math.ceil(rows / GRAD_ACCUM) if rows else None
        avail = TRAIN_DEADLINE_S - (time.time() - t0) - startup_s - 4 * 45
        max_steps = int(avail // step_s)
        if steps_per_epoch:
            max_steps = min(max_steps, steps_per_epoch)
        status.update(phase="train", probe_step_s=round(step_s, 1), probe_startup_s=round(startup_s), train_rows=rows,
                      steps_per_epoch=steps_per_epoch, max_steps=max_steps,
                      epochs=round(max_steps / steps_per_epoch, 3) if steps_per_epoch else None,
                      projected_train_s=round(startup_s + max_steps * step_s),
                      probe={k: [v for _, v in _floats(lines, k)] for k in METRICS}, probe_s=round(time.time() - t0),
                      probe_tail=[t for _, t in lines if "Tokenizing" in t or "degenerate" in t.lower()][-6:])
        _write_status(status)
        runs.commit()
        if probe_only:
            status["phase"] = "probe_done"
            _write_status(status)
            stop.set()
            runs.commit()
            return status
        if max_steps < 20:
            status["phase"] = "aborted_too_slow"
            _write_status(status)
            stop.set()
            runs.commit()
            return status
    else:
        status.update(max_steps=max_steps)
        _write_status(status)

    if os.path.isdir(OUT) and os.listdir(OUT):
        shutil.move(OUT, f"{OUT}-stale-{int(time.time())}")
    rc, lines = _run([*caps, f"--max_steps={max_steps}"], f"{LOGS}/train.log", t0 + TRAIN_TIMEOUT_S - 150)
    metrics = {k: [v for _, v in _floats(lines, k)] for k in METRICS}
    status.update(phase="done" if rc == 0 else "train_failed", train_rc=rc, metrics=metrics,
                  steps_logged=len(metrics["loss"]), elapsed_s=round(time.time() - t0),
                  dollars=round((time.time() - t0) / 3600 * DOLLARS_PER_HOUR, 2),
                  out_files=sorted(os.listdir(OUT)) if os.path.isdir(OUT) else [], tail=[t for _, t in lines[-30:]])
    _write_status(status)
    stop.set()
    runs.commit()
    return status


@app.local_entrypoint()
def prep_main(source: str = SOURCE, split_dir: str = SPLIT):
    print(json.dumps(prep.remote(source, split_dir), indent=1))


@app.local_entrypoint()
def train_main(max_steps: int = 0, probe_only: bool = False):
    print(json.dumps(train.remote(max_steps, probe_only), indent=1, default=str))
