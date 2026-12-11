"""CPU: copy the Inkling-2-Mini modeling sources out of the Halo and vLLM images for the causality audit."""
import modal

from test2_sft import image as _halo_image
from common import vllm_base

app = modal.App("smoke-noise-src")
halo_image = _halo_image.add_local_python_source("test2_sft")
vllm_image = vllm_base.add_local_python_source("common", "test2_sft")


@app.function(image=halo_image, cpu=2, memory=4096, timeout=5 * 60)
def halo_src():
    import glob, os, transformers
    d = os.path.dirname(transformers.__file__)
    out = {"version": transformers.__version__}
    for p in glob.glob(f"{d}/models/inkling2*/*.py"):
        out[os.path.relpath(p, d)] = open(p).read()
    return out


@app.function(image=vllm_image, cpu=2, memory=4096, timeout=5 * 60)
def vllm_src():
    import glob, os, vllm
    d = os.path.dirname(vllm.__file__)
    out = {"version": vllm.__version__}
    for p in glob.glob(f"{d}/model_executor/models/*inkling*.py"):
        out[os.path.relpath(p, d)] = open(p).read()
    return out


@app.local_entrypoint()
def main():
    import pathlib
    root = pathlib.Path("C:/proj/halo-workdir/smoke/noise/src")
    for tag, f in (("halo", halo_src), ("vllm", vllm_src)):
        for name, text in f.remote().items():
            p = root / tag / name.replace("/", "__")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text.encode())
            print(tag, name, len(text))
