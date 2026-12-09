"""Noise check for the fold: determinism, causality and batching of Halo's and vLLM's Inkling-2-Mini log-probs.

    modal run modal_smoke/noise.py

  weights (CPU)  merged tensors vs bf16(base_fp32 + scale * B @ A), all 120
  halo (H200)    remote/noise_halo.py: bf16 flex, bf16 eager, fp32 flex; base and adapter; bs=1 and batched
  vllm (H100)    base and /merged/smoke, prefix caching off, temperature 0, prompt_logprobs: one request at a time
                 (each twice), truncations, then concurrent
Outputs: halo-runs:/smoke/noise/{halo.json,vllm.json,weights.json,vllm-*.log}
"""
import modal

from common import models, runs, vllm_base, vllm_cmd, wait_healthy
from test2_sft import image as _halo_image

app = modal.App("smoke-noise")
OUT = "/runs/smoke/noise"
vllm_image = vllm_base.add_local_python_source("common", "test2_sft")
halo_image = _halo_image.add_local_python_source("test2_sft")


@app.function(image=halo_image, cpu=8, memory=65536, volumes={"/models": models, "/runs": runs}, timeout=20 * 60)
def weights():
    import json, math
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import sys
    sys.path.insert(0, "/smoke")
    from fold_lora import load_adapter
    from pathlib import Path
    import os
    os.makedirs(OUT, exist_ok=True)
    base, merged, adapter = Path("/models/base/Inkling-2-Mini"), Path("/models/merged/smoke"), Path("/runs/checkpoints/smoke-sft")
    cfg, scale, pairs = load_adapter(adapter)
    wmap = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    mmap = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    res = {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "use_rslora": bool(cfg.get("use_rslora")),
           "scale_used": scale, "scale_expected": cfg["lora_alpha"] / (math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["r"]),
           "target_modules": cfg.get("target_modules"), "tensors": {}}
    total = equal = 0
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
        total += m.numel(); equal += n_eq; worst = max(worst, d)
    # one untouched tensor, to show the rest is a byte copy
    other = next(k for k in wmap if k not in pairs and "layers.0." in k)
    with safe_open(str(base / wmap[other]), "pt") as fb, safe_open(str(merged / mmap[other]), "pt") as fm:
        res["untouched_sample"] = {other: bool(torch.equal(fb.get_tensor(other), fm.get_tensor(other)))}
    res.update(n_tensors=len(pairs), elements=total, equal=equal, max_abs_diff=worst)
    json.dump(res, open(f"{OUT}/weights.json", "w"), indent=1)
    runs.commit()
    return {k: v for k, v in res.items() if k != "tensors"}


@app.function(image=halo_image, gpu="H200", cpu=8, memory=131072, volumes={"/models": models, "/runs": runs},
              timeout=20 * 60)
def halo():
    import os, subprocess, time
    t = time.time()
    os.makedirs(OUT, exist_ok=True)
    runs.reload()
    try:
        r = subprocess.run(["python", "/smoke/noise_halo.py", "--base", "/models/base/Inkling-2-Mini", "--adapter",
                            "/runs/checkpoints/smoke-sft", "--rows", "/runs/smoke/sft/sft.jsonl",
                            "--out", f"{OUT}/halo.json", "--budget-s", str(8 * 60)],
                           capture_output=True, text=True, cwd="/smoke", timeout=10 * 60,
                           env={**os.environ, "PYTHONPATH": "/workspace:/smoke"})
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as exc:
        rc, so, se = "timeout", str(exc.stdout)[-2000:], str(exc.stderr)[-3000:]
    runs.commit()
    return {"rc": rc, "wall_s": round(time.time() - t), "stdout": so[-2000:], "stderr": se[-3000:]}


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=20 * 60)
def vllm():
    import json, shutil, subprocess, time, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    models.reload()
    runs.reload()
    h = json.load(open(f"{OUT}/halo.json"))
    seqs, P = h["ids"], h["prefix"]
    trunc = (462, 463, 470, 512, 640, 1024, 1500, 2048, 3000)
    out = {"startup_s": {}, "wall_s": {}}

    def score(ids):
        body = json.dumps({"model": "thinkingmachines/inkling-2-mini", "prompt": ids, "max_tokens": 1,
                           "temperature": 0, "prompt_logprobs": 0}).encode()
        req = urllib.request.Request("http://localhost:8000/v1/completions", body, {"Content-Type": "application/json"})
        plp = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["prompt_logprobs"]
        return [entry[str(tid)]["logprob"] for tid, entry in zip(ids[1:], plp[1:])]

    def serve(model_dir, tag):
        log_path = f"/tmp/vllm-{tag}.log"
        log = open(log_path, "w")
        proc = subprocess.Popen(vllm_cmd(model_dir, extra=["--no-enable-prefix-caching"]), stdout=log,
                                stderr=subprocess.STDOUT)
        t1 = time.time()
        try:
            out["startup_s"][tag] = round(wait_healthy(proc, 5 * 60, log_path))
            r = {"prefix": score(seqs[0][:P]), "prefix_again": score(seqs[0][:P]),
                 "rows": [score(s) for s in seqs], "rows_again": [score(s) for s in seqs],
                 "trunc": {str(L): score(seqs[0][:L]) for L in trunc}}
            with ThreadPoolExecutor(8) as ex:
                r["concurrent_rows"] = list(ex.map(score, seqs))
            with ThreadPoolExecutor(2) as ex:
                r["concurrent_AB"] = list(ex.map(score, [seqs[5], seqs[7]]))
            with ThreadPoolExecutor(9) as ex:
                r["concurrent_prefix_rows"] = list(ex.map(score, [seqs[0][:P]] + seqs))
            out[tag] = r
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except Exception:
                proc.kill()
            log.close()
            shutil.copy(log_path, f"{OUT}/vllm-{tag}.log")
            out["wall_s"][tag] = round(time.time() - t1)
            json.dump(out, open(f"{OUT}/vllm.json", "w"))
            runs.commit()

    serve("/models/merged/smoke", "merged")
    if time.time() - t0 < 5 * 60:
        serve("/models/base/Inkling-2-Mini", "base")
    out["total_s"] = round(time.time() - t0)
    json.dump(out, open(f"{OUT}/vllm.json", "w"))
    runs.commit()
    return {k: out[k] for k in ("startup_s", "wall_s", "total_s")}


@app.local_entrypoint()
def main(skip_halo: bool = False, skip_vllm: bool = False):
    import json, pathlib, subprocess
    w = weights.spawn()
    if not skip_halo:
        h = halo.remote()
        print("halo:", json.dumps(h, indent=1))
        if h["rc"] not in (0,):
            print("halo did not finish cleanly; vLLM still runs if halo.json has the ids")
    if not skip_vllm:
        print("vllm:", json.dumps(vllm.remote(), indent=1))
    print("weights:", json.dumps(w.get(), indent=1))
    local = pathlib.Path("C:/proj/halo-workdir/smoke/noise")
    local.mkdir(parents=True, exist_ok=True)
    for name in ("halo.json", "vllm.json", "weights.json", "vllm-merged.log", "vllm-base.log"):
        subprocess.run(["modal", "volume", "get", "--force", "halo-runs", f"smoke/noise/{name}", str(local / name)])
