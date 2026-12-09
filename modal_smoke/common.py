"""Shared Modal objects for the Inkling-2-Mini smoke tests."""
import modal

models = modal.Volume.from_name("halo-models", version=2)
runs = modal.Volume.from_name("halo-runs", version=2)

WORK = "C:/proj/halo-competition/halo-private-work"
TOKENIZER = "C:/proj/halo-competition/mini-tokenizer"
MODEL_DIR = "/models/base/Inkling-2-Mini"
SERVED_NAME = "thinkingmachines/inkling-2-mini"

# The vllm/vllm-openai:nightly image ships Python 3.14, which Modal cannot detect, so install the nightly wheel instead.
vllm_base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("vllm", pre=True, extra_options="--extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match")
)


def vllm_cmd(model_dir, max_len=16384, extra=()):
    return ["vllm", "serve", model_dir, "--served-model-name", SERVED_NAME, "--port", "8000",
            "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.90",
            "--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
            *extra]


def wait_healthy(proc, deadline_s, log_path):
    import time, urllib.request
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with {proc.returncode}; see {log_path}")
        try:
            if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM not healthy after {deadline_s}s; see {log_path}")
