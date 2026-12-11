"""FINAL EVAL: base vs M2 vs M3 on locked test + fresh contracts (8k-512k), then the public suites. Hard cap $35.

    modal run --detach C:/proj/halo-workdir/evals/final/modal_final.py          # spawns one remote chain
    modal volume get --force halo-runs /evals/final/chain.json .                 # progress

chain (CPU) runs, one at a time: contracts for base, M2, M3; then suites for base, M2, M3. Every GPU second is written
to halo-runs:/evals/final/spend/<invocation>.json as a heartbeat; each GPU call kills itself once the total would pass
STOP_USD, and the chain stops between steps when the projection passes it. Any failure ends the chain.
"""
import json, os, time
import modal

app = modal.App("final-eval")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)
WORK = "C:/proj/halo-competition/halo-private-work"
TOKENIZER = "C:/proj/halo-competition/mini-tokenizer"
HERE = "C:/proj/halo-workdir/evals/final"
OUT = "/runs/evals/final"
SERVED = "thinkingmachines/inkling-2-mini"
DIRS = {"base": "/models/base/Inkling-2-Mini", "m2": "/models/merged/M2", "m3": "/models/merged/M3"}
CAP_USD, STOP_USD = 35.0, 33.0       # STOP leaves room for teardown, the CPU chain and the last heartbeat
RATE = 5.5 / 3600                    # $/s, 1x H100 + 8 cores + 64 GB, rounded up from E1's ~$5.3/h
STEPS = [("contracts", t) for t in DIRS] + [("suites", t) for t in DIRS]
GUESS_S = {"contracts": 2700, "suites": 1800}    # only until the first model of a phase has been measured

# Identical layers to E1/E2/E3/seed2, so Modal reuses the built image (vLLM 0.35 nightly, Python 3.12 wheel).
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


def spent_s():
    """GPU seconds billed so far over all invocations, from their heartbeats (+60 s each for start and teardown)."""
    d, total = f"{OUT}/spend", 0
    for f in os.listdir(d) if os.path.isdir(d) else []:
        total += json.load(open(f"{d}/{f}"))["gpu_s"] + 60
    return total


def count(path):
    return sum(1 for l in open(path, encoding="utf-8") if l.strip()) if os.path.exists(path) else 0


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=3 * 3600)
def gpu(phase, tag):
    import shutil, subprocess, threading, urllib.request, uuid
    t0 = time.time()
    runs.reload(); models.reload()
    before = spent_s()
    os.makedirs(f"{OUT}/spend", exist_ok=True)
    me = f"{OUT}/spend/{phase}-{tag}-{uuid.uuid4().hex[:8]}.json"
    limit_s = min(STOP_USD / RATE - before, 2.8 * 3600)
    parts = ["test", "fresh"] if phase == "contracts" else ["suites"]
    rec = {"phase": phase, "tag": tag, "parts": {}, "spent_before_usd": round(before * RATE, 2)}
    stop, lock = threading.Event(), threading.Lock()
    current = {}

    def sync(final=False):
        with lock:
            for part, local in list(current.items()):
                dst = f"{OUT}/{tag}/{part}"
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
            json.dump({"phase": phase, "tag": tag, "start": t0, "gpu_s": time.time() - t0, "final": final}, open(me, "w"))
            runs.commit()

    def beat():
        while not stop.wait(60):
            try:
                sync()
            except Exception as e:
                print("sync", repr(e), flush=True)

    sync()
    th = threading.Thread(target=beat, daemon=True); th.start()
    logp = f"/tmp/vllm-{phase}.log"
    log = open(logp, "w")
    # Contracts: E1-E3's 16384. The suites' document questions use halo_eval's 32768 window, so the server needs more.
    proc = subprocess.Popen(["vllm", "serve", DIRS[tag], "--served-model-name", SERVED, "--port", "8000",
                             "--max-model-len", "16384" if phase == "contracts" else "36864",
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
        for part in parts:
            local, dst = f"/tmp/out-{tag}-{part}", f"{OUT}/{tag}/{part}"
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
                         "--what", part, "--output", local, "--workers", "16" if part == "suites" else "64"],
                        cwd="/work", stdout=dl, stderr=subprocess.STDOUT,
                        timeout=max(1, limit_s - (time.time() - t0))).returncode
                except subprocess.TimeoutExpired:
                    p["rc"] = "stopped: budget or time limit"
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
        os.makedirs(f"{OUT}/{tag}", exist_ok=True)
        shutil.copy(logp, f"{OUT}/{tag}/vllm-{phase}.log")
        sync(final=True)
    rec["gpu_s"] = round(time.time() - t0)
    return rec


@app.function(image=chain_image, cpu=0.25, memory=512, volumes={"/runs": runs}, timeout=10 * 3600)
def chain():
    runs.reload()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/chain.json"
    state = json.load(open(path)) if os.path.exists(path) else {"steps": {}}
    state.pop("error", None)

    def save(phase):
        runs.reload()
        state.update(phase=phase, spent_usd=round(spent_s() * RATE, 2), cap_usd=CAP_USD,
                     updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(path, "w") as fh:
            json.dump(state, fh, indent=1)
        runs.commit()

    try:
        for i, (phase, tag) in enumerate(STEPS):
            name = f"{phase}-{tag}"
            if state["steps"].get(name, {}).get("ok"):
                continue
            def est(ph):
                got = [s["gpu_s"] for n, s in state["steps"].items() if n.startswith(ph) and s.get("ok")]
                return max(got) if got else GUESS_S[ph]
            runs.reload()
            projected = (spent_s() + sum(est(p) for p, t in STEPS[i:]
                                         if not state["steps"].get(f"{p}-{t}", {}).get("ok"))) * RATE
            state["projected_usd"] = round(projected, 2)
            if projected > CAP_USD:
                save("stopped: projected spend passes the cap")
                return state
            save(f"running {name}")
            r = gpu.remote(phase, tag)
            # A few questions may stay missing after three tries; the report lists them. More than 2% is a failure.
            r["ok"] = all(p["rc"] in (0, 3) and p["done"] >= 0.98 * p["total"] for p in r["parts"].values())
            state["steps"][name] = r
            if not r["ok"]:
                raise RuntimeError(f"{name} did not finish: {json.dumps(r)[:1500]}")
            if i == 2:
                state["contracts_done"] = True
        save("done")
    except Exception as e:
        state["error"] = repr(e)[:3000]
        save(f"failed while {state.get('phase')}")
    return state


@app.local_entrypoint()
def main():
    print("chain call", chain.spawn().object_id)
