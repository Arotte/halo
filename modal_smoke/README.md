# Inkling-2-Mini smoke tests on Modal

Credentials: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment. Volumes `halo-models` (weights) and `halo-runs`
(outputs), both v2. Run from this folder.

| File | What | GPU |
| --- | --- | --- |
| `prep.py::download` | Inkling-2-Mini into `halo-models:/base/Inkling-2-Mini` | CPU |
| `probe.py` | vLLM nightly wheel: version, `inkling` reasoning and tool parsers | CPU |
| `test1_rollouts.py` | vLLM serves base Mini; `train_data.rollout` dev 20 + train 40, efforts low/high | 1x H100, 60 min cap |
| `rollout_base.py` | base rollouts for SFT data: vLLM serves base Mini, `train_data.rollout` over the whole train split (4x low, seed 17) into `halo-runs:/rollouts/s0-base`; resumes on a second call, progress is `progress.json` on the volume (`modal volume get`) | 1x H100, 100 min per call |
| `summarize_rollouts.py` | local: pass rate, scores, tokens and model time per effort; scores a baseline predictions file | none |
| `test2_sft.py` | Halo 1.3.1 (`halo:hopper-1.3.1`) LoRA r16 attention SFT, 5 steps, batch dump + label roles | 1x H200, 30 min cap |
| `test3_fold.py` | fold the adapter (`remote/fold_lora.py`), Halo vs vLLM log-probs | CPU + 1x H200 + 1x H100 |
| `noise.py` | fold noise check: weight check, Halo (`remote/noise_halo.py`: bf16/eager/fp32, bs=1, truncations, padded batches), vLLM one request at a time / concurrent | CPU + 1x H200 + 1x H100 |
| `noise_src.py` | copies the Inkling-2-Mini modeling sources out of the Halo image for the audit | CPU |
| `analyze_noise.py` | local: tables from the noise outputs (`tables.md`) | none |

The `vllm/vllm-openai:nightly` image ships Python 3.14, which Modal cannot detect, so the vLLM image installs the
nightly wheel (`--extra-index-url https://wheels.vllm.ai/nightly`) on debian-slim Python 3.12.
