"""CPU-only prep: download Inkling-2-Mini into halo-models:/base/Inkling-2-Mini and probe the vLLM nightly image.

    modal run modal_smoke/prep.py::download
"""
import modal

app = modal.App("smoke-prep")
models = modal.Volume.from_name("halo-models", version=2)

dl_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.34", "hf_transfer")


@app.function(image=dl_image, volumes={"/models": models}, cpu=8, memory=16384, timeout=60 * 60)
def download():
    import os, time
    from huggingface_hub import snapshot_download
    t = time.time()
    path = snapshot_download("thinkingmachines/Inkling-2-Mini", local_dir="/models/base/Inkling-2-Mini",
                             max_workers=16)
    models.commit()
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    print(f"downloaded {total/1e9:.1f} GB in {time.time()-t:.0f}s to {path}")


