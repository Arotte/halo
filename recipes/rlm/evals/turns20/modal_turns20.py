"""20-turn cap: base and M3 on the locked test + fresh contracts (8k-512k), seed 17. Hard cap $10.

    modal run --detach C:/proj/halo-workdir/evals/turns20/modal_turns20.py
    modal volume get --force halo-runs /evals/turns20/chain.json .        # progress

Same image, vLLM flags, driver and settings as ../final/modal_final.py (seed 17); only the RLM root turn cap
differs (MAX_TURNS 20 instead of 10, still the 8k window). The two runs (base, M3) go in parallel, each on 1x H100. Each GPU call stops
its driver once its own share of the cap is used, so the two together cannot pass STOP_USD.
"""
import json, os, time
import modal

app = modal.App("turns20-eval")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)
WORK = "C:/proj/halo-competition/halo-private-work"
TOKENIZER = "C:/proj/halo-competition/mini-tokenizer"
HERE = "C:/proj/halo-workdir/evals/turns20"
OUT = "/runs/evals/turns20"
SERVED = "thinkingmachines/inkling-2-mini"
DIRS = {"base": "/models/base/Inkling-2-Mini", "m3": "/models/merged/M3"}
SEEDS = (17,)
MAX_TURNS = 20
CAP_USD, STOP_USD = 10.0, 9.3
RATE = 5.5 / 3600
RUNS = [(s, t) for s in SEEDS for t in DIRS]
# Base is capped far more often, so it gets the bigger share; seed 17 at 10 turns needed 1,389 s (base), 996 s (M3).
PER_CALL_S = {"base": 3500, "m3": STOP_USD / RATE - 3500 - 2 * 60}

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
    .add_local_dir(f"{WORK}/train_data", "/work/train_data",
                   ignore=["corpus*", "out", "tests", "**/__pycache__", "*.json"])
    .add_local_dir(TOKENIZER, "/work/mini-tokenizer")
    .add_local_file(f"{HERE}/final_driver.py", "/e/final_driver.py")
)
chain_image = modal.Image.debian_slim(python_version="3.12")


def count(path):
    return sum(1 for l in open(path, encoding="utf-8") if l.strip()) if os.path.exists(path) else 0


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=3 * 3600)
def gpu(seed, tag):
    import shutil, subprocess, threading, urllib.request
    t0 = time.time()
    runs.reload(); models.reload()
    base = f"{OUT}/s{seed}/{tag}"
    os.makedirs(f"{OUT}/spend", exist_ok=True)
    me = f"{OUT}/spend/s{seed}-{tag}.json"
    rec = {"seed": seed, "tag": tag, "parts": {}}
    stop, lock = threading.Event(), threading.Lock()
    current = {}

    def sync(final=False):
        with lock:
            for part, local in list(current.items()):
                dst = f"{base}/{part}"
                os.makedirs(dst, exist_ok=True)
                for name in os.listdir(local):
                    if name.startswith("ledger") and not final:
                        continue
                    if name == "traces.jsonl":
                        data = open(f"{local}/{name}", "rb").read()
                        open(f"{dst}/{name}.tmp", "wb").write(data[: data.rfind(b"\n") + 1])
                        os.replace(f"{dst}/{name}.tmp", f"{dst}/{name}")
                    else:
                        shutil.copy(f"{local}/{name}", f"{dst}/{name}")
            json.dump({"seed": seed, "tag": tag, "start": t0, "gpu_s": time.time() - t0, "final": final}, open(me, "w"))
            runs.commit()

    def beat():
        while not stop.wait(60):
            try:
                sync()
            except Exception as e:
                print("sync", repr(e), flush=True)

    sync()
    th = threading.Thread(target=beat, daemon=True); th.start()
    logp = "/tmp/vllm.log"
    log = open(logp, "w")
    proc = subprocess.Popen(["vllm", "serve", DIRS[tag], "--served-model-name", SERVED, "--port", "8000",
                             "--max-model-len", "16384",
                             "--gpu-memory-utilization", "0.90", "--reasoning-parser", "inkling",
                             "--enable-auto-tool-choice", "--tool-call-parser", "inkling"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {proc.returncode}")
            if time.time() - t0 > 15 * 60:
                raise TimeoutError("vLLM not healthy after 15 min")
            try:
                if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                    break
            except Exception:
                pass
            time.sleep(5)
        rec["vllm_startup_s"] = round(time.time() - t0)
        for part in ("test", "fresh"):
            local, dst = f"/tmp/out-{part}", f"{base}/{part}"
            os.makedirs(local, exist_ok=True)
            if os.path.exists(f"{dst}/traces.jsonl"):
                shutil.copy(f"{dst}/traces.jsonl", f"{local}/traces.jsonl")
            current[part] = local
            t1 = time.time()
            p = rec["parts"][part] = {}
            with open(f"{local}/driver.log", "w") as dl:
                try:
                    p["rc"] = subprocess.run(
                        ["/opt/evalenv/bin/python", "/e/final_driver.py", "--tokenizer-dir", "/work/mini-tokenizer",
                         "--what", part, "--output", local, "--workers", "64", "--seed", str(seed), "--max-turns", str(MAX_TURNS)],
                        cwd="/work", stdout=dl, stderr=subprocess.STDOUT,
                        timeout=max(1, PER_CALL_S[tag] - (time.time() - t0))).returncode
                except subprocess.TimeoutExpired:
                    p["rc"] = "stopped: budget limit"
            p.update(wall_s=round(time.time() - t1), done=count(f"{local}/traces.jsonl"),
                     total=int(open(f"{local}/total.txt").read()) if os.path.exists(f"{local}/total.txt") else None,
                     tail=open(f"{local}/driver.log").read()[-1500:])
            if p["rc"] not in (0, 3):
                break
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        log.close()
        stop.set(); th.join(120)
        os.makedirs(base, exist_ok=True)
        shutil.copy(logp, f"{base}/vllm.log")
        sync(final=True)
    rec["gpu_s"] = round(time.time() - t0)
    return rec


@app.function(image=chain_image, cpu=0.25, memory=512, volumes={"/runs": runs}, timeout=4 * 3600)
def chain():
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/chain.json"
    state = {"steps": {}, "cap_usd": CAP_USD, "per_call_s": {k: round(v) for k, v in PER_CALL_S.items()}, "max_turns": MAX_TURNS}
    calls = {f"s{s}-{t}": gpu.spawn(s, t) for s, t in RUNS}
    for name, c in calls.items():
        try:
            r = c.get()
            r["ok"] = all(p["rc"] in (0, 3) and p["done"] >= 0.98 * p["total"] for p in r["parts"].values())
        except Exception as e:
            r = {"ok": False, "error": repr(e)[:2000]}
        state["steps"][name] = r
        state["spent_usd"] = round(sum(x.get("gpu_s", 0) + 60 for x in state["steps"].values()) * RATE, 2)
        state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        runs.reload()
        with open(path, "w") as fh:
            json.dump(state, fh, indent=1)
        runs.commit()
    return state


@app.local_entrypoint()
def main():
    print("chain call", chain.spawn().object_id)
