"""OOLONG rerun with a reasoning budget, for base, M2, M3. One H100, one model at a time. Hard cap $3.

    modal run --detach C:/proj/halo-workdir/evals/final/oolong-fix/modal_fix.py

Run 2: resumes run 1. Every container's time limit comes from what is left of the $2.75, less 60-90 s per container.
"""
import json, os, time
import modal

app = modal.App("oolong-fix")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)
WORK = "C:/proj/halo-competition/halo-private-work"
TOKENIZER = "C:/proj/halo-competition/mini-tokenizer"
HERE = "C:/proj/halo-workdir/evals/final/oolong-fix"
OUT = "/runs/evals/final/oolong-fix"
SERVED = "thinkingmachines/inkling-2-mini"
DIRS = {"base": "/models/base/Inkling-2-Mini", "m2": "/models/merged/M2", "m3": "/models/merged/M3"}
RATE, MAX_S = 5.5 / 3600, 540
CAP_USD, SPENT_USD = 2.75, 0.92          # Peter's cap; run 1 (base, stopped at its time limit)
ORDER = ["m2", "m3", "base"]             # base only needs its last 12 items

# Same layers as modal_final.py, so the built image is reused.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("vllm", pre=True,
                    extra_options="--extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match")
    .apt_install("curl")
    .run_commands("uv venv --python 3.12 /opt/evalenv")
    .add_local_file(f"{WORK}/eval/requirements.txt", "/tmp/req/requirements.txt", copy=True)
    .add_local_file(f"{WORK}/eval/scorer-requirements.txt", "/tmp/req/scorer-requirements.txt", copy=True)
    .run_commands("VIRTUAL_ENV=/opt/evalenv uv pip install -r /tmp/req/requirements.txt")
    .add_local_dir(f"{WORK}/eval", "/work/eval", ignore=["tests", "**/__pycache__", "docs"])
    .add_local_dir(TOKENIZER, "/work/mini-tokenizer")
    .add_local_file(f"{HERE}/fix_driver.py", "/e/fix_driver.py")
    .add_local_file(f"{HERE}/budget.py", "/e/budget.py")
    .add_local_dir(f"{HERE}/blank-mmlu", "/e/blank-mmlu")
)
chain_image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=MAX_S + 60, max_containers=1)
def gpu(tag, max_s):
    import shutil, subprocess, urllib.request
    t0 = time.time()
    models.reload()
    dst, logp = f"{OUT}/{tag}", "/tmp/vllm.log"
    runs.reload(); os.makedirs(dst, exist_ok=True)
    log = open(logp, "w")
    # 32768 is the hard context limit; the final eval's server was started at 36864, which no request used.
    proc = subprocess.Popen(["vllm", "serve", DIRS[tag], "--served-model-name", SERVED, "--port", "8000",
                             "--max-model-len", "32768", "--gpu-memory-utilization", "0.90",
                             "--reasoning-parser", "inkling",
                             "--enable-auto-tool-choice", "--tool-call-parser", "inkling"],
                            stdout=log, stderr=subprocess.STDOUT)
    rec = {"tag": tag}
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {proc.returncode}")
            if time.time() - t0 > min(300, max_s):
                raise TimeoutError("vLLM not healthy after 5 min")
            try:
                if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                    break
            except Exception:
                pass
            time.sleep(3)
        rec["startup_s"] = round(time.time() - t0)
        with open(f"{dst}/driver.log", "w") as dl:
            try:
                rec["rc"] = subprocess.run(
                    ["/opt/evalenv/bin/python", "/e/fix_driver.py", "--tokenizer-dir", "/work/mini-tokenizer",
                     "--blank-mmlu", f"/e/blank-mmlu/{tag}.json", "--output", dst], stdout=dl,
                    stderr=subprocess.STDOUT, timeout=max(1, max_s - (time.time() - t0))).returncode
            except subprocess.TimeoutExpired:
                rec["rc"] = "stopped: time cap"
        rec["tail"] = open(f"{dst}/driver.log").read()[-1500:]
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except Exception:
            proc.kill()
        log.close()
        shutil.copy(logp, f"{dst}/vllm.log")
        runs.commit()
    rec["gpu_s"] = round(time.time() - t0)
    return rec


@app.function(image=chain_image, cpu=0.25, memory=512, volumes={"/runs": runs}, timeout=2 * 3600)
def chain():
    os.makedirs(OUT, exist_ok=True)
    state = {"steps": {}, "state": "running", "run1_usd": SPENT_USD}

    def save():
        runs.reload()
        state["spent_usd"] = round(SPENT_USD + sum(s["gpu_s"] + 60 for s in state["steps"].values()) * RATE, 2)
        with open(f"{OUT}/chain.json", "w") as fh:
            json.dump(state, fh, indent=1)
        runs.commit()

    for tag in ORDER:
        save()
        left = (CAP_USD - SPENT_USD) / RATE - sum(s["gpu_s"] + 60 for s in state["steps"].values()) - 90
        max_s = int(min(480, left))
        if max_s < 200:
            state["state"] = f"stopped before {tag}: budget"
            save()
            return state
        try:
            r = gpu.remote(tag, max_s)
        except Exception as e:                       # container killed by Modal: bill the whole allowance
            r = {"tag": tag, "error": repr(e)[:500], "gpu_s": max_s + 60}
        state["steps"][tag] = r
        if r.get("rc") not in (0, "stopped: time cap"):
            state["state"] = f"stopped at {tag}"
            save()
            return state
    state["state"] = "done"
    save()
    return state


@app.local_entrypoint()
def main():
    print("chain call", chain.spawn().object_id)
