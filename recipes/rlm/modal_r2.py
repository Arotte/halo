"""RLM GRPO round 2 as one detached Modal chain: sample M2 -> groups -> prep -> train -> fold to M3 -> dev gate.

    modal run --detach recipes/rlm/modal_r2.py --ids C:/proj/halo-workdir/grpo-r2/r2-questions.txt
    modal volume get --force halo-runs /logs/grpo-r2/chain.json .    # progress; no container started

    modal run --detach recipes/rlm/modal_r2.py::resume --data C:/proj/halo-workdir/grpo-r2/clean/grpo.jsonl

resume starts at prep, from the sampling already on the volume and a repaired groups file.

The chain runs in a small CPU container, so it outlives this machine. Each stage reuses round 1's function
(rollout_base, modal_grpo, modal_e2) with round 2's paths. A stage that fails stops the chain, and nothing is retried:
each stage first writes a marker on the volume and refuses to start if it is there, so a container Modal restarts
after a preemption stops instead of paying twice. The stages' timeouts add up to under $30.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

SMOKE = "C:/proj/halo-private-smoke-wt/modal_smoke"
WORK = "C:/proj/halo-competition/halo-private-work"
if modal.is_local():
    sys.path[:0] = [str(Path(__file__).resolve().parent), SMOKE]
else:
    sys.path[:0] = ["/r2/rlm", "/r2/smoke"]
import modal_e2 as e2  # noqa: E402
import modal_grpo as g  # noqa: E402
import rollout_base as rb  # noqa: E402

app = modal.App("grpo-r2-mini-rlm")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)
VOLUMES = {"/models": models, "/runs": runs}

LOGS = "/runs/logs/grpo-r2"
DATA = "/runs/data/grpo-r2"
SPLIT = f"{DATA}/r2-split"
TRACES = "/runs/rollouts/s2-m2/traces.jsonl"
CKPT = "/runs/checkpoints/t3-grpo-r2"
M2, M3 = "/models/merged/M2", "/models/merged/M3"
SAMPLES, SEED = 8, 23
H100, H200 = 5.3, g.DOLLARS_PER_HOUR
SAMPLE_S, GATE_S = 80 * 60, 25 * 60


def _ship(image):
    if modal.is_local():
        here = Path(__file__).resolve().parent
        image = (image.add_local_dir(here, "/r2/rlm", ignore=["**/__pycache__"])
                 .add_local_dir(SMOKE, "/r2/smoke", ignore=["**/__pycache__", "remote"])
                 .add_local_file(f"{WORK}/train_data/eval-hashes.json", "/r2/eval-hashes.json"))
    return image


vllm_image = _ship(e2.image)
halo_image = _ship(g.image)
chain_image = _ship(modal.Image.debian_slim(python_version="3.12"))


def _once(stage):
    runs.reload()
    os.makedirs(LOGS, exist_ok=True)
    marker = f"{LOGS}/started-{stage}"
    if os.path.exists(marker):
        raise RuntimeError(f"{stage} was already started once; round 2 never reruns a stage")
    Path(marker).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    runs.commit()


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, volumes=VOLUMES, timeout=SAMPLE_S + 300)
def sample(ids):
    _once("sample")
    return rb.rollout.local("s2-m2", SEED, [{"efforts": ["low"] * SAMPLES, "ids": ids}], SAMPLE_S, M2)


@app.function(image=vllm_image, cpu=4, memory=32768, volumes=VOLUMES, timeout=20 * 60)
def groups():
    _once("groups")
    r = subprocess.run(["/opt/evalenv/bin/python", "-X", "utf8", "/r2/rlm/groups_r2.py", "/work", TRACES,
                        DATA, "/r2/eval-hashes.json"], capture_output=True, text=True)
    runs.commit()
    if r.returncode:
        raise RuntimeError(f"groups: {r.stdout[-1500:]} {r.stderr[-3000:]}")
    return json.loads(Path(f"{DATA}/stats.json").read_text())


@app.function(image=halo_image, cpu=16, memory=65536, volumes=VOLUMES, timeout=30 * 60)
def prep(source=f"{DATA}/grpo.jsonl", marker="prep"):
    _once(marker)
    g.MODEL = M2
    return g.prep.local(source, SPLIT)


@app.function(image=halo_image, gpu="H200", cpu=8.0, memory=98304, volumes=VOLUMES, timeout=g.TRAIN_TIMEOUT_S)
def train():
    _once("train")
    g.MODEL, g.SPLIT, g.OUT, g.LOGS = M2, SPLIT, CKPT, "/runs/logs/t3-grpo-r2"
    g.RECIPE = "/workspace/recipes/rlm/grpo-offline-r2.yaml"
    return g.train.local()


@app.function(image=vllm_image, cpu=8, memory=65536, volumes=VOLUMES, timeout=25 * 60)
def fold(adapter):
    _once("fold")
    models.reload()
    if os.path.exists(M3):
        raise RuntimeError(f"{M3} exists already")
    e2.BASE, e2.MERGED, e2.OUT = M2, M3, "/runs/evals/e3"
    return e2.fold_remote.local(adapter)


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, volumes=VOLUMES, timeout=GATE_S)
def gate():
    _once("gate")
    e2.OUT = "/runs/evals/e3"
    e2.PER_MODEL_S = 15 * 60
    return e2.gate_remote.local(("m3",))


@app.function(image=chain_image, cpu=0.25, memory=512, volumes=VOLUMES, timeout=6 * 3600)
def chain(ids, clean_data=None):
    tag = "-resume" if clean_data else ""
    _once(f"chain{tag}")
    state = {"phase": "start", "stages": {}}

    def save(phase):
        state.update(phase=phase, updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        Path(f"{LOGS}/chain{tag}.json").write_text(json.dumps(state, indent=1, default=str))
        runs.commit()

    def stage(name, fn, *args, rate=0.0, check, keep):
        save(f"running {name}")
        t0 = time.time()
        out = fn.remote(*args)
        wall = time.time() - t0
        state["stages"][name] = {"wall_s": round(wall), "dollars_at_most": round(wall / 3600 * rate, 2), **keep(out)}
        if not check(out):
            raise RuntimeError(f"{name} did not pass its check: {json.dumps(keep(out), default=str)[:1500]}")
        return out

    try:
        if not clean_data:
            want = len(ids) * SAMPLES
            stage("sample", sample, ids, rate=H100,
                  check=lambda o: o["rc"] == [0] and o["traces_after"] >= 0.97 * want,
                  keep=lambda o: {k: o.get(k) for k in ("rc", "traces_after", "gpu_s")})
            stage("groups", groups, rate=0.6, check=lambda o: o["groups"] >= 150,
                  keep=lambda o: {k: o.get(k) for k in ("groups", "skipped", "mean_reward", "leak_guard_dropped")})
        stage("prep", prep, clean_data or f"{DATA}/grpo.jsonl", f"prep{tag}", rate=1.5,
              check=lambda o: o["covered_by_cap"] >= 0.95 and o["mask_sample"]["tool_turn_tokens"] > 0
              and o["mask_sample"]["tool_turn_tokens_trained"] == 0,
              keep=lambda o: {k: o[k] for k in ("train_groups", "max_prompt_length", "max_completion_length",
                                                "covered_by_cap")}
              | {k: o["mask_sample"][k] for k in ("tool_turn_tokens", "tool_turn_tokens_trained")})
        t = stage("train", train, rate=H200, check=lambda o: o["phase"] == "done",
                  keep=lambda o: {k: o.get(k) for k in ("phase", "max_steps", "steps_per_epoch", "dollars", "tail")})
        steps = [f for f in t["out_files"] if f.startswith("checkpoint-")]
        last = max(steps, key=lambda f: int(f.split("-")[1]))
        stage("fold", fold, f"{CKPT}/{last}", rate=0.9,
              check=lambda o: o["rc"] == 0 and o["weights"]["bit_exact"] and all(o["weights"]["untouched_sample"].values()),
              keep=lambda o: {"adapter": last, "rc": o["rc"], "weights": o.get("weights"), "stderr": o.get("stderr")})
        stage("gate", gate, rate=H100,
              check=lambda o: o["models"]["m3"].get("rc") == 0 and o["models"]["m3"]["traces_after"] == 400,
              keep=lambda o: {"gpu_s": o["gpu_s"], "m3": o["models"]["m3"]})
        save("done")
    except Exception as e:
        state["error"] = repr(e)[:3000]
        save(f"failed while {state['phase']}")
    return state


@app.local_entrypoint()
def main(ids: str):
    question_ids = Path(ids).read_text().split()
    assert len(question_ids) == len(set(question_ids)) == 550
    print("chain call", chain.spawn(question_ids).object_id)


@app.local_entrypoint()
def resume(data: str):
    with runs.batch_upload() as batch:  # refuses to overwrite
        batch.put_file(data, "/data/grpo-r2/grpo-clean.jsonl")
    print("chain call", chain.spawn([], f"{DATA}/grpo-clean.jsonl").object_id)
