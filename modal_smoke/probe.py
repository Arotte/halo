"""CPU-only probe of the vLLM nightly image: version and the Inkling parsers.

    modal run modal_smoke/probe.py
"""
import modal

app = modal.App("smoke-probe")
# The vllm/vllm-openai:nightly image ships Python 3.14, which Modal cannot detect, so install the nightly wheel instead.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("vllm", pre=True, extra_options="--extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match")
)


@app.function(image=vllm_image, cpu=4, memory=16384, timeout=20 * 60)
def probe():
    import subprocess
    import vllm
    print("vllm", vllm.__version__)
    try:
        from vllm.reasoning import ReasoningParserManager
        names = sorted(getattr(ReasoningParserManager, "reasoning_parsers", {}) or getattr(ReasoningParserManager, "lazy_parsers", {}))
        print("reasoning parsers:", [n for n in names if "ink" in n.lower()], len(names))
    except Exception as e:
        print("reasoning parser list failed", e)
    try:
        from vllm.tool_parsers import ToolParserManager
    except Exception:
        from vllm.entrypoints.openai.tool_parsers import ToolParserManager
    names = sorted(set(getattr(ToolParserManager, "tool_parsers", {})) | set(getattr(ToolParserManager, "lazy_parsers", {})))
    print("tool parsers:", [n for n in names if "ink" in n.lower()], len(names))
    out = subprocess.run("pip list 2>/dev/null | grep -i -E '^(torch|transformers|vllm|flashinfer)'; grep -ril inkling2_loop $(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')/model_executor/models | head",
                         shell=True, capture_output=True, text=True)
    print(out.stdout, out.stderr[-500:])
