"""Base rollouts for SFT data: serve base Inkling-2-Mini on vLLM nightly (one H100) and run train_data.rollout over the
whole train split (default efforts: four low-effort samples per question, seed 17).

    modal run --detach rollout_base.py::main                              # start or resume; survives this machine
    modal volume get --force halo-runs /rollouts/s0-base/progress.json .   # progress, no container started

A targeted run (only some questions, another seed, another output), with an optional second pass in the same
container (more samples for a subset; samples are keyed by index, so the second pass adds only the indexes past
the first pass's count):

    modal run --detach rollout_base.py::main --output s0b-base --seed 18 --efforts "low low low"
        --only-ids ids-need.txt --extra-ids ids-r2c6.txt --extra-efforts "low low low low" --limit-min 75
    (one command; the ID files hold one question ID per line, read on this machine)

--model-dir serves another model, e.g. a merged one: --model-dir /models/merged/M1 --output s1-m1

rollout.py resumes from the traces already written, so a second call continues where the first stopped. One call
stops itself after LIMIT_S. Outputs in halo-runs:/rollouts/s0-base/: traces.jsonl, meta.json, ledger.sqlite,
vllm.log, progress.json, and invocations.jsonl (one line per call: start, end, GPU seconds, traces before/after).
"""
import modal

from common import MODEL_DIR, TOKENIZER, WORK, models, runs, vllm_base, vllm_cmd, wait_healthy

app = modal.App("rlm-rollouts-s0-base")

image = (
    vllm_base.apt_install("curl")
    .run_commands("uv venv --python 3.12 /opt/evalenv")
    .add_local_file(f"{WORK}/eval/requirements.txt", "/tmp/req/requirements.txt", copy=True)
    .add_local_file(f"{WORK}/eval/scorer-requirements.txt", "/tmp/req/scorer-requirements.txt", copy=True)
    .run_commands("VIRTUAL_ENV=/opt/evalenv uv pip install -r /tmp/req/requirements.txt")
    # eval/data/contracts/train is untracked in git but on disk, so it ships with the folder.
    .add_local_dir(f"{WORK}/eval", "/work/eval", ignore=["tests", "**/__pycache__", "docs"])
    .add_local_dir(f"{WORK}/train_data", "/work/train_data",
                   ignore=["corpus*", "out", "tests", "**/__pycache__", "*.json"])
    .add_local_dir(TOKENIZER, "/work/mini-tokenizer")
    .add_local_python_source("common")
)

LIMIT_S = 100 * 60
SYNC_S = 120
WORKERS = 64


def _count_lines(path):
    import os
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _sync(src_dir, dst_dir, final=False):
    """Copy the local outputs to the volume: traces only up to their last full line, the ledger only at the end."""
    import os, shutil
    os.makedirs(dst_dir, exist_ok=True)
    traces = os.path.join(src_dir, "traces.jsonl")
    if os.path.exists(traces):
        data = open(traces, "rb").read()
        data = data[: data.rfind(b"\n") + 1]
        tmp = os.path.join(dst_dir, "traces.jsonl.tmp")
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, os.path.join(dst_dir, "traces.jsonl"))
    names = ["meta.json"] + (["ledger.sqlite"] if final else [])
    for name in names:
        if os.path.exists(os.path.join(src_dir, name)):
            shutil.copy(os.path.join(src_dir, name), os.path.join(dst_dir, name))
    runs.commit()


@app.function(image=image, gpu="H100", volumes={"/models": models, "/runs": runs}, timeout=LIMIT_S + 10 * 60,
              cpu=8, memory=65536)
def rollout(output="s0-base", seed=17, passes=None, limit_s=LIMIT_S, model_dir=MODEL_DIR):
    """model_dir: the weights vLLM serves (a merged model under /models/merged, or the base). passes: a list of {"efforts": [...], "ids": [...] or None}, run in order. None: the whole split, 4x low."""
    import json, os, shutil, subprocess, threading, time
    t_start = time.time()
    OUT = f"/runs/rollouts/{output}"
    limit_s = min(limit_s, LIMIT_S)
    passes = passes or [{"efforts": ["low"] * 4, "ids": None}]
    local = "/tmp/out"
    os.makedirs(local, exist_ok=True)
    runs.reload()
    for name in ("traces.jsonl", "meta.json", "ledger.sqlite"):
        if os.path.exists(f"{OUT}/{name}"):
            shutil.copy(f"{OUT}/{name}", f"{local}/{name}")
    before = _count_lines(f"{local}/traces.jsonl")
    log_path = "/tmp/vllm.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(vllm_cmd(model_dir), stdout=log, stderr=subprocess.STDOUT)
    stop = threading.Event()
    record = {"start": t_start, "traces_before": before, "seed": seed, "model_dir": model_dir,
              "passes": [{"efforts": p["efforts"], "ids": len(p["ids"]) if p["ids"] else "all"} for p in passes]}

    def progress():
        while not stop.wait(SYNC_S):
            _sync(local, OUT)
            with open(f"{OUT}/progress.json", "w") as fh:
                json.dump({"traces": _count_lines(f"{local}/traces.jsonl"), "traces_before": before,
                           "elapsed_s": round(time.time() - t_start), "updated": time.time()}, fh)
            runs.commit()

    syncer = threading.Thread(target=progress, daemon=True)
    try:
        record["vllm_startup_s"] = round(wait_healthy(proc, 25 * 60, log_path))
        print("vLLM healthy after", record["vllm_startup_s"], "s", flush=True)
        syncer.start()
        record["rc"], record["stdout_tail"], record["stderr_tail"] = [], "", ""
        for i, p in enumerate(passes):
            cmd = ["/opt/evalenv/bin/python", "-m", "train_data.rollout", "--url", "http://localhost:8000",
                   "--tokenizer-dir", "/work/mini-tokenizer", "--split", "train", "--output", local,
                   "--workers", str(WORKERS), "--seed", str(seed), "--efforts", *p["efforts"]]
            if p["ids"]:
                ids_path = f"/tmp/ids-{i}.txt"
                with open(ids_path, "w") as fh:
                    fh.write("\n".join(p["ids"]) + "\n")
                cmd += ["--only-ids", ids_path]
            budget = limit_s - (time.time() - t_start) - 120
            try:
                r = subprocess.run(cmd, cwd="/work", timeout=budget, capture_output=True, text=True)
                record["rc"].append(r.returncode)
                record["stdout_tail"] += r.stdout[-1500:]
                record["stderr_tail"] += r.stderr[-1000:]
            except subprocess.TimeoutExpired:
                record["rc"].append("timeout (resume with another call)")
                break
    finally:
        stop.set()
        if syncer.is_alive():
            syncer.join(120)
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        log.close()
        _sync(local, OUT, final=True)
        shutil.copy(log_path, f"{OUT}/vllm.log")
        record.update(end=time.time(), gpu_s=round(time.time() - t_start),
                      traces_after=_count_lines(f"{local}/traces.jsonl"))
        with open(f"{OUT}/invocations.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        runs.commit()
    print(json.dumps({k: v for k, v in record.items() if not k.endswith("_tail")}), flush=True)
    return record


@app.local_entrypoint()
def main(output: str = "s0-base", seed: int = 17, efforts: str = "low low low low", only_ids: str = "",
         extra_ids: str = "", extra_efforts: str = "", limit_min: int = 100, model_dir: str = MODEL_DIR):
    import json

    def ids(path):
        return open(path, encoding="utf-8").read().split() if path else None

    passes = [{"efforts": efforts.split(), "ids": ids(only_ids)}]
    if extra_ids:
        passes.append({"efforts": (extra_efforts or efforts).split(), "ids": ids(extra_ids)})
    print(json.dumps(rollout.remote(output, seed, passes, limit_min * 60, model_dir), indent=1, default=str))

