"""Smoke test 1: serve base Inkling-2-Mini on vLLM nightly (one H100) and run the 8k-window RLM rollouts on it.

    modal run modal_smoke/test1_rollouts.py

Outputs: halo-runs:/smoke/dev, /smoke/train (traces.jsonl, meta.json, ledger.sqlite), /smoke/vllm-test1.log, /smoke/test1.json
"""
import modal

from common import MODEL_DIR, TOKENIZER, WORK, models, runs, vllm_base, vllm_cmd, wait_healthy

app = modal.App("smoke-test1")

image = (
    vllm_base.apt_install("curl")
    .run_commands("uv venv --python 3.12 /opt/evalenv")
    .add_local_file(f"{WORK}/eval/requirements.txt", "/tmp/req/requirements.txt", copy=True)
    .add_local_file(f"{WORK}/eval/scorer-requirements.txt", "/tmp/req/scorer-requirements.txt", copy=True)
    .run_commands("VIRTUAL_ENV=/opt/evalenv uv pip install -r /tmp/req/requirements.txt")
    .add_local_dir(f"{WORK}/eval", "/work/eval", ignore=["tests", "**/__pycache__", "docs"])
    .add_local_dir(f"{WORK}/train_data", "/work/train_data",
                   ignore=["corpus*", "out", "tests", "**/__pycache__", "*.json"])
    .add_local_dir(TOKENIZER, "/work/mini-tokenizer")
    .add_local_python_source("common")
)

LIMIT_S = 60 * 60  # hard GPU budget for this test


@app.function(image=image, gpu="H100", volumes={"/models": models, "/runs": runs}, timeout=LIMIT_S,
              cpu=8, memory=65536)
def run():
    import json, os, shutil, subprocess, time
    t_start = time.time()
    left = lambda: LIMIT_S - (time.time() - t_start)  # noqa: E731
    os.makedirs("/runs/smoke", exist_ok=True)
    log_path = "/tmp/vllm.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(vllm_cmd(MODEL_DIR), stdout=log, stderr=subprocess.STDOUT)
    summary = {"gpu": "H100"}

    def save():
        summary["elapsed_s"] = round(time.time() - t_start)
        shutil.copy(log_path, "/runs/smoke/vllm-test1.log")
        for name in ("dev", "train"):
            src = f"/tmp/smoke/{name}"
            if os.path.isdir(src):
                shutil.copytree(src, f"/runs/smoke/{name}", dirs_exist_ok=True)
        with open("/runs/smoke/test1.json", "w") as fh:
            json.dump(summary, fh, indent=1)
        runs.commit()

    try:
        summary["vllm_startup_s"] = round(wait_healthy(proc, 25 * 60, log_path))
        print("vLLM healthy after", summary["vllm_startup_s"], "s", flush=True)
        for split, limit in (("dev", 20), ("train", 40)):
            budget = left() - 180
            if budget < 120:
                summary[split] = "skipped: out of time"
                break
            t = time.time()
            cmd = ["/opt/evalenv/bin/python", "-m", "train_data.rollout", "--url", "http://localhost:8000",
                   "--tokenizer-dir", "/work/mini-tokenizer", "--split", split, "--limit", str(limit),
                   "--efforts", "low", "high", "--output", f"/tmp/smoke/{split}"]
            try:
                r = subprocess.run(cmd, cwd="/work", timeout=budget, capture_output=True, text=True)
                summary[split] = {"rc": r.returncode, "wall_s": round(time.time() - t),
                                  "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}
            except subprocess.TimeoutExpired:
                summary[split] = {"rc": "timeout", "wall_s": round(time.time() - t)}
            print(split, summary[split], flush=True)
            save()
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        log.close()
        save()
    return summary


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=1))
