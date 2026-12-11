"""E2: fold the t2 GRPO round-1 adapter into M1 (the adapter trained over M1's weights), then the dev gate on M2 alone.

    modal run recipes/rlm/modal_e2.py::fold --adapter /runs/checkpoints/t2-grpo-r1/checkpoint-N   # CPU: -> /merged/M2
    modal run --detach recipes/rlm/modal_e2.py::gate   # 1x H100: M2, E1's settings
    modal volume get --force halo-runs /evals/e2/progress.json .   # progress, no container started

The settings are E1's (modal_e1.py), so M2 compares with E1's base and M1 numbers.
fold runs fold_lora.py (W += scale * B @ A in fp32, stored bf16; scale = alpha / r) and then checks every folded
tensor against bf16(base_fp32 + scale * B @ A) and one untouched tensor against the base.

gate serves each model on vLLM nightly and runs train_data.rollout (the evaluation's RLM, 8k-window settings: window
8192, root 2048, reader 1024, answer 2048, conform-final) over the whole dev split: low effort, seed 17, temperature
0.6, top-p 0.95 (the OpenRouter dev runs' sampling; rollout.py itself sends no top-p, so the driver adds it). The
reader runs on the same server as the root. Outputs in halo-runs:/evals/e2/m2/ (traces.jsonl, meta.json,
ledger.sqlite, vllm.log), invocations.jsonl (GPU seconds per call) and progress.json. A second call resumes.
"""
import modal

app = modal.App("seed2-gate")
models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)

WORK = "C:/proj/halo-competition/halo-private-work"
TOKENIZER = "C:/proj/halo-competition/mini-tokenizer"
BASE = "/models/merged/M1"  # the fold base: the round-1 adapter trained over M1
MERGED = "/models/merged/M2"
OUT = "/runs/evals/seed2"
SERVED_NAME = "thinkingmachines/inkling-2-mini"
TEMPERATURE, TOP_P, SEED, WORKERS = 0.6, 0.95, 18, 64
PER_MODEL_S = 22 * 60  # one model's rollout must end by here (expected ~6 min for 400 questions)

# The same layers as the smoke tests' rollout image, so Modal reuses the built image; the vLLM nightly wheel ships
# torch and safetensors, which is all the fold needs.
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
)
if modal.is_local():
    from pathlib import Path
    HERE = Path("C:/proj/halo-private/recipes/rlm")
    image = image.add_local_file(HERE / "fold_lora.py", "/e1/fold_lora.py")

DRIVER = f"""
import sys
sys.path.insert(0, "/work")
from train_data import rollout, vllm_router
_build = vllm_router.VLLMRouter.build_payload
def build_payload(self, *a, **k):
    payload = _build(self, *a, **k)
    payload["top_p"] = {TOP_P}
    return payload
vllm_router.VLLMRouter.build_payload = build_payload
rollout.main()
"""


@app.function(image=image, cpu=8, memory=65536, volumes={"/models": models, "/runs": runs}, timeout=40 * 60)
def fold_remote(adapter):
    import json, os, subprocess, sys, time
    import torch
    from pathlib import Path
    from safetensors import safe_open
    t0 = time.time()
    runs.reload()
    models.reload()
    os.makedirs(OUT, exist_ok=True)
    r = subprocess.run([sys.executable, "/e1/fold_lora.py", "--base", BASE, "--adapter", adapter, "--out", MERGED],
                       capture_output=True, text=True)
    out = {"rc": r.returncode, "stdout": r.stdout[-2000:], "stderr": r.stderr[-3000:], "fold_s": round(time.time() - t0)}
    if r.returncode:
        return out
    models.commit()
    sys.path.insert(0, "/e1")
    from fold_lora import load_adapter
    base, merged = Path(BASE), Path(MERGED)
    cfg, scale, pairs = load_adapter(Path(adapter))
    wmap = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    mmap = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    res = {"adapter": adapter, "base": BASE, "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "use_rslora": bool(cfg.get("use_rslora")),
           "scale_used": scale, "tensors": {}}
    total = equal = changed_total = 0
    worst = 0.0
    for name, ab in sorted(pairs.items()):
        with safe_open(str(base / wmap[name]), "pt") as fb, safe_open(str(merged / mmap[name]), "pt") as fm:
            w, m = fb.get_tensor(name), fm.get_tensor(name)
        ref = (w.float() + scale * (ab["B"].float() @ ab["A"].float())).to(w.dtype)
        n_eq = int((ref == m).sum())
        d = (ref.float() - m.float()).abs().max().item()
        changed = int((m != w).sum())
        res["tensors"][name] = {"numel": m.numel(), "equal": n_eq, "max_abs_diff": d, "changed_vs_base": changed,
                                "dtype": str(m.dtype)}
        total += m.numel(); equal += n_eq; worst = max(worst, d); changed_total += changed
    others = [k for k in wmap if k not in pairs and "layers.0." in k][:3]
    res["untouched_sample"] = {}
    for other in others:
        with safe_open(str(base / wmap[other]), "pt") as fb, safe_open(str(merged / mmap[other]), "pt") as fm:
            res["untouched_sample"][other] = bool(torch.equal(fb.get_tensor(other), fm.get_tensor(other)))
    res.update(n_tensors=len(pairs), elements=total, equal=equal, max_abs_diff=worst,
               changed_vs_base=changed_total, bit_exact=(equal == total), check_s=round(time.time() - t0))
    json.dump(res, open(f"{OUT}/weights.json", "w"), indent=1)
    runs.commit()
    out["weights"] = {k: v for k, v in res.items() if k != "tensors"}
    return out


def _count_lines(path):
    import os
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _sync(src, dst, final=False):
    import os, shutil
    os.makedirs(dst, exist_ok=True)
    traces = os.path.join(src, "traces.jsonl")
    if os.path.exists(traces):
        data = open(traces, "rb").read()
        data = data[: data.rfind(b"\n") + 1]
        with open(os.path.join(dst, "traces.jsonl.tmp"), "wb") as fh:
            fh.write(data)
        os.replace(os.path.join(dst, "traces.jsonl.tmp"), os.path.join(dst, "traces.jsonl"))
    for name in ["meta.json"] + (["ledger.sqlite"] if final else []):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), os.path.join(dst, name))


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=1150)  # hard stop: about $1.86
def gate_remote(tags=("m2", "m3")):
    import json, os, shutil, subprocess, threading, time, urllib.request
    t_start = time.time()
    runs.reload()
    models.reload()
    dirs = {tag: f"/models/merged/{tag.upper()}" for tag in tags}
    os.makedirs(OUT, exist_ok=True)
    with open("/tmp/e2_driver.py", "w") as fh:
        fh.write(DRIVER)
    record = {"start": t_start, "models": {}}
    state = {"tag": None, "local": None}
    stop = threading.Event()

    def progress():
        while not stop.wait(90):
            if state["local"]:
                _sync(state["local"], f"{OUT}/{state['tag']}")
            with open(f"{OUT}/progress.json", "w") as fh:
                json.dump({"tag": state["tag"], "traces": _count_lines(f"{state['local']}/traces.jsonl")
                           if state["local"] else 0, "elapsed_s": round(time.time() - t_start),
                           "models": record["models"], "updated": time.time()}, fh)
            runs.commit()

    syncer = threading.Thread(target=progress, daemon=True)
    syncer.start()
    try:
        for tag in tags:
            t0 = time.time()
            local, dst = f"/tmp/out-{tag}", f"{OUT}/{tag}"
            os.makedirs(local, exist_ok=True)
            for name in ("traces.jsonl", "meta.json", "ledger.sqlite"):
                if os.path.exists(f"{dst}/{name}"):
                    shutil.copy(f"{dst}/{name}", f"{local}/{name}")
            rec = {"traces_before": _count_lines(f"{local}/traces.jsonl")}
            record["models"][tag] = rec
            state.update(tag=tag, local=local)
            log_path = f"/tmp/vllm-{tag}.log"
            log = open(log_path, "w")
            proc = subprocess.Popen(
                ["vllm", "serve", dirs[tag], "--served-model-name", SERVED_NAME, "--port", "8000",
                 "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--reasoning-parser", "inkling",
                 "--enable-auto-tool-choice", "--tool-call-parser", "inkling"],
                stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"vLLM exited with {proc.returncode} ({tag})")
                    if time.time() - t0 > 15 * 60:
                        raise TimeoutError(f"vLLM not healthy after 15 min ({tag})")
                    try:
                        if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                            break
                    except Exception:
                        pass
                    time.sleep(5)
                rec["vllm_startup_s"] = round(time.time() - t0)
                print(tag, "vLLM healthy after", rec["vllm_startup_s"], "s", flush=True)
                cmd = ["/opt/evalenv/bin/python", "/tmp/e2_driver.py", "--url", "http://localhost:8000",
                       "--tokenizer-dir", "/work/mini-tokenizer", "--split", "dev", "--output", local,
                       "--workers", str(WORKERS), "--seed", str(SEED), "--temperature", str(TEMPERATURE),
                       "--efforts", "low"]
                try:
                    r = subprocess.run(cmd, cwd="/work", timeout=PER_MODEL_S, capture_output=True, text=True)
                    rec["rc"], rec["stdout_tail"], rec["stderr_tail"] = r.returncode, r.stdout[-1500:], r.stderr[-1500:]
                except subprocess.TimeoutExpired:
                    rec["rc"] = "timeout (resume with another call)"
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except Exception:
                    proc.kill()
                log.close()
                _sync(local, dst, final=True)
                shutil.copy(log_path, f"{dst}/vllm.log")
                rec.update(traces_after=_count_lines(f"{local}/traces.jsonl"), wall_s=round(time.time() - t0))
                runs.commit()
            print(tag, json.dumps({k: v for k, v in rec.items() if not k.endswith("_tail")}), flush=True)
    finally:
        stop.set()
        syncer.join(120)
        record.update(end=time.time(), gpu_s=round(time.time() - t_start))
        with open(f"{OUT}/invocations.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        with open(f"{OUT}/progress.json", "w") as fh:
            json.dump({"done": True, "gpu_s": record["gpu_s"], "models": record["models"]}, fh)
        runs.commit()
    return record


@app.local_entrypoint()
def fold(adapter: str):
    import json
    print(json.dumps(fold_remote.remote(adapter), indent=1))


@app.local_entrypoint()
def gate(tags: str = "m2 m3"):
    import json
    print(json.dumps(gate_remote.remote(tuple(tags.split())), indent=1, default=str))
