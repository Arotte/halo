"""Smoke test 3: fold the smoke-sft attention LoRA into the release, then compare log-probs.

    modal run modal_smoke/test3_fold.py

  fold (CPU)     remote/fold_lora.py: halo-runs:/checkpoints/smoke-sft -> halo-models:/merged/smoke
  halo (H200)    remote/halo_logprobs.py: Halo's forward + the adapter on ~8 held sequences (SFT rows)
  vllm (H100)    vLLM serves /merged/smoke; prompt_logprobs for the same token ids (and the base, if time allows)
Outputs: halo-runs:/smoke/test3/{halo_logprobs.json,vllm_logprobs.json,test3.json,vllm.log}
"""
import modal

from common import models, runs, vllm_base, vllm_cmd, wait_healthy
from test2_sft import image as _halo_image

app = modal.App("smoke-test3")
OUT = "/runs/smoke/test3"
vllm_image = vllm_base.add_local_python_source("common", "test2_sft")
halo_image = _halo_image.add_local_python_source("test2_sft")


@app.function(image=halo_image, cpu=8, memory=65536, volumes={"/models": models, "/runs": runs}, timeout=40 * 60)
def fold():
    import subprocess
    runs.reload()
    r = subprocess.run(["python", "/smoke/fold_lora.py", "--base", "/models/base/Inkling-2-Mini", "--adapter",
                        "/runs/checkpoints/smoke-sft", "--out", "/models/merged/smoke"], capture_output=True, text=True)
    models.commit()
    return {"rc": r.returncode, "stdout": r.stdout[-2000:], "stderr": r.stderr[-3000:]}


@app.function(image=halo_image, gpu="H200", cpu=8, memory=131072, volumes={"/models": models, "/runs": runs},
              timeout=15 * 60)
def halo():
    import os, subprocess, time
    t = time.time()
    os.makedirs(OUT, exist_ok=True)
    r = subprocess.run(["python", "/smoke/halo_logprobs.py", "--base", "/models/base/Inkling-2-Mini", "--adapter",
                        "/runs/checkpoints/smoke-sft", "--rows", "/runs/smoke/sft/sft.jsonl", "--n", "8",
                        "--out", f"{OUT}/halo_logprobs.json"], capture_output=True, text=True, cwd="/workspace",
                       timeout=13 * 60)
    runs.commit()
    return {"rc": r.returncode, "wall_s": round(time.time() - t), "stdout": r.stdout[-2000:], "stderr": r.stderr[-3000:]}


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, volumes={"/models": models, "/runs": runs},
              timeout=25 * 60)
def vllm(with_base: bool = True):
    import json, shutil, subprocess, time, urllib.request
    t0 = time.time()
    models.reload()
    runs.reload()
    seqs = json.load(open(f"{OUT}/halo_logprobs.json"))["seqs"]
    out = {"startup_s": {}}

    def serve_and_score(model_dir, tag):
        log_path = f"/tmp/vllm-{tag}.log"
        log = open(log_path, "w")
        proc = subprocess.Popen(vllm_cmd(model_dir, extra=["--no-enable-prefix-caching"]), stdout=log,
                                stderr=subprocess.STDOUT)
        try:
            out["startup_s"][tag] = round(wait_healthy(proc, 12 * 60, log_path))
            res = []
            for s in seqs:
                body = json.dumps({"model": "thinkingmachines/inkling-2-mini", "prompt": s["ids"], "max_tokens": 1,
                                   "temperature": 0, "prompt_logprobs": 0}).encode()
                req = urllib.request.Request("http://localhost:8000/v1/completions", body,
                                             {"Content-Type": "application/json"})
                plp = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["prompt_logprobs"]
                res.append([entry[str(tid)]["logprob"] for tid, entry in zip(s["ids"][1:], plp[1:])])
            return res
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except Exception:
                proc.kill()
            log.close()
            shutil.copy(log_path, f"{OUT}/vllm-{tag}.log")

    out["merged"] = serve_and_score("/models/merged/smoke", "merged")
    if with_base and time.time() - t0 < 10 * 60:
        out["base"] = serve_and_score("/models/base/Inkling-2-Mini", "base")
    json.dump(out, open(f"{OUT}/vllm_logprobs.json", "w"))
    runs.commit()
    return {k: v for k, v in out.items() if k == "startup_s"} | {"wall_s": round(time.time() - t0)}


def gaps(a, b):
    d = sorted(abs(x - y) for sa, sb in zip(a, b) for x, y in zip(sa, sb))
    return {"tokens": len(d), "mean": sum(d) / len(d), "p95": d[int(0.95 * (len(d) - 1))], "max": d[-1]}


@app.local_entrypoint()
def main(skip_fold: bool = False, with_base: bool = True):
    import json
    import pathlib
    import subprocess
    fold_call = None if skip_fold else fold.spawn()
    h = halo.remote()
    print("halo:", json.dumps(h, indent=1))
    if fold_call is not None:
        f = fold_call.get()
        print("fold:", json.dumps(f, indent=1))
        if f["rc"]:
            raise SystemExit("fold failed")
    if h["rc"]:
        raise SystemExit("halo log-probs failed")
    v = vllm.remote(with_base=with_base)
    print("vllm:", json.dumps(v, indent=1))
    local = pathlib.Path("C:/proj/halo-workdir/smoke/test3")
    local.mkdir(parents=True, exist_ok=True)
    for name in ("halo_logprobs.json", "vllm_logprobs.json"):
        subprocess.run(["modal", "volume", "get", "--force", "halo-runs", f"smoke/test3/{name}", str(local / name)],
                       check=True)
    hl = json.loads((local / "halo_logprobs.json").read_text())
    vl = json.loads((local / "vllm_logprobs.json").read_text())
    adapter = [s["adapter"] for s in hl["seqs"]]
    base = [s["base"] for s in hl["seqs"]]
    result = {"halo_adapter_vs_vllm_merged": gaps(adapter, vl["merged"]),
              "halo_base_vs_vllm_merged": gaps(base, vl["merged"]),
              "halo_adapter_vs_halo_base": gaps(adapter, base)}
    if "base" in vl:
        result["halo_base_vs_vllm_base"] = gaps(base, vl["base"])
        result["vllm_merged_vs_vllm_base"] = gaps(vl["merged"], vl["base"])
    result.update(attn=hl["attn_implementation"], vllm=v, halo=h["wall_s"])
    (local / "test3.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
