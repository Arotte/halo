# Reproducing Inkling-2-Mini RLM contracts (M3)

Made for the White Circle Halo competition, track ft-inkling. Trained with Halo on Modal.

One command runs every stage in order:

    MINI=/path/to/mini-tokenizer bash recipes/rlm/reproduce.sh all

`bash recipes/rlm/reproduce.sh <stage>` runs one stage. The stages are `data`, `s0`, `sft`, `r1`, `r2` and `evals`.

Before the first run:

- Log in to the Modal CLI.
- Use Python 3.12+ with `recipes/rlm/eval/requirements.txt` installed.
- Create the Modal volumes `halo-models` and `halo-runs`, with the base weights at `halo-models:/base/Inkling-2-Mini`.
- Point the local-path constants at this checkout. They sit at the top of each Modal app: `WORK`, `TOKENIZER`, `HERE` and `SMOKE`, and the same in `modal_smoke/common.py`. `WORK` is `recipes/rlm`, the folder that holds `eval/` and `train_data/`.

The runs that made M3 started each stage with `modal run --detach` and called the same functions. Every cost below is Modal GPU and CPU time.

## The chain

| # | Stage | What runs | Seed, sampling | Hardware, cost |
|---|---|---|---|---|
| 1 | data | `train_data.sources` collects 400 distractor filings: EX-10 286, EX-4 91, EX-3 23, filed 2026-10-01 to 2026-12-08. EX-10 text comes from the ZipLime/sec-8k-events mirror at revision ac9d19a. EX-3 and EX-4 come from sec.gov. Then `train_data.build` (240 packages, 1,200 questions), `guard check` and `train_data.chat` (3,000 UltraChat rows) | build 20261209, chat 17 | CPU, $0 |
| 2 | s0 | Base Mini samples the train split with `modal_smoke/rollout_base.py`: 4 runs per question, then 3 to 4 more for questions with no pass yet (`ids/ids-need.txt`, `ids/ids-r2c6.txt`) | seeds 17 and 18, low effort, temperature 1.0 | 1x H100, 5,790 GPU-s, about $8.5 |
| 3 | sft | `train_data.pick` keeps the 2 shortest fully correct traces per question, and the chat rows make up 15% of the result: 15,084 contract turn rows and 2,662 chat rows. `modal_sft.py` trains a LoRA with `sft-mini-rlm.yaml`: r16, alpha 32, attention only, lr 1e-4, 2 epochs. `modal_e1.py` folds checkpoint-120 into the base, which gives M1, then runs the dev gate | seed 17 | 1x H200, $11.79. Fold and gate about $1.4 |
| 4 | r1 | 550 questions that the base got partly right (`ids/r1-questions.txt`). M1 answers each 8 times. `train_data.grpo groups --reasoning` builds the groups. `modal_grpo.py` trains with `grpo-offline-r1.yaml`: dr_grpo, z_norm, lr 5e-5, 1 epoch, LoRA r16/alpha 32. `modal_e2.py` folds checkpoint-268 into M1, which gives M2, then runs the dev gate | sampling seed 21, low effort, temperature 1.0. Training seed 17 | 1x H100 sampling ($4.49), 1x H200 training ($14.65). Round total about $20.4 |
| 5 | r2 | `modal_r2.py` runs the chain: M2 samples `ids/r2-questions.txt` 8 times each, `groups_r2.py` builds the groups, `grpo-offline-r2.yaml` trains (mean_center, 1.5x push on each group's best completion), the final checkpoint (271) is folded into M2, which gives M3, then the dev gate runs | sampling seed 23, low effort, temperature 1.0. Training seed 17 | about $18.4 |
| 6 | evals | `evals/seed2`: M2 against M3 on dev at seed 18. `evals/final`: base, M2 and M3 on the locked test and fresh splits and the public suites. `evals/final/oolong-fix`: OOLONG and MMLU-Pro rerun with an 8,192-token reasoning budget | seed 17 (and 18 for the dev check), low effort, temperature 0.6, top-p 0.95 | 1x H100. $0.95, $8.96 and $2.44 |

Total: about $73 of Modal time.

Each LoRA adapter is applied to the merged model of the stage before it, and the fold is W += (alpha/r)·B·A = 2.0·B·A in fp32, stored as bf16:

- M1 = base + SFT adapter
- M2 = M1 + round-1 adapter
- M3 = M2 + round-2 adapter

`fold_lora.py` checks every folded tensor bit for bit.

## Evaluation settings

Every evaluation uses the evaluation's RLM with the 8k-window settings: window 8192, root 2048, reader 1024, answer 2048, conform-final. Reader and root are the same model. Each question gets one sample, served by vLLM nightly. Results: `evals/final/report.md` and `evals/final/oolong-fix/report.md`.

Model choice: on dev, M2 was the pick. M3 falsely accused clean contracts on Compare documents (C6) in 11 of 54 cases over two seeds, against 0 of 54 for M2 (`evals/seed2/report.md`). M3 was chosen as the final model after the locked test results were seen. On test and fresh together, M3's Compare documents (C6) false accusations were 9 of 92, against 7 of 92 for M2.

Seeds 18 and 19 repeat the contract part of the final eval for base and M3, with the same image, settings and driver; only the request seed changes. `evals/final/seeds/seeds.md` has each seed and the mean over seeds 17, 18 and 19.

## Scoring a model on one GPU, without Modal

`eval_local.sh` runs the contract evaluation on the local GPU, for example inside the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`, mounted at `/workspace`):

    MODEL=Arotte2/inkling2-mini-rlm-contracts SEED=17 bash recipes/rlm/eval_local.sh
    MODEL=thinkingmachines/Inkling-2-Mini     SEED=17 bash recipes/rlm/eval_local.sh

It needs internet access but no tokens, once the model and the evalsets repo are public. It installs vLLM 0.35.0 in its own venv, because the Halo trainer image has no vLLM, and the evaluation's requirements in a second venv, both under `~/.cache/rlm-eval`. It downloads the test and fresh splits from `Arotte2/inkling2-mini-rlm-contracts-evalsets` and checks them against the recorded sha256. It then downloads the model, serves it with the same vLLM flags as the final eval, and runs the same driver (`evals/final/final_driver.py`) at the 8k-window settings with the given seed. Finally it prints the summary that `score_local.py` computes: the overall mean, each task, each size bin, the Find risks (C3) headline and false flags, the Compare documents (C6) false accusations and the FINAL rate. On the seed-17 traces, `score_local.py` gives the same numbers as `evals/final/score_final.py`.

- `SEED`: we ran 17, 18 and 19.
- `SPLITS`: defaults to `test fresh`, which is 1,400 questions. `dev` is also available.
- `LIMIT`: runs a sample of N questions per split.
- `OUT`: the result folder. It defaults to `recipes/rlm/runs/<model>-s<SEED>`.

One H100 takes about 30 minutes per model and seed: about 8 minutes of setup on the first run, then about 20 minutes for the questions. We tested the script once in the Halo image on 1x H100, with base Mini and 10 dev questions.

## Data

The data in git and the data on Hugging Face:

- In git: the dev split, the corpus, the everyday and external suites, and the contamination audit (`eval/data`).
- Not in git: the locked test and fresh splits. They are in the dataset repo `Arotte2/inkling2-mini-rlm-contracts-evalsets`. Their hashes are recorded in `evals/final/data-sha256.txt`.
- On Hugging Face: the training rows are in `Arotte2/inkling2-mini-rlm-contracts-sft`, `-grpo-r1` and `-grpo-r2`.
