# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @Arotte
- Branch of the public fork that holds the final code: work

## What changed and why

Contract sets for one deal can fill hundreds of pages, and many of them are confidential, so the model must run on the owner's computer. A small local model can read only 8,192 tokens (about 12 pages) in one request. We use a recursive language model (RLM): the documents stay in a restricted Python console, and the model reads them piece by piece through tool calls, for example a search or a printed excerpt, until it gives a final answer with a supporting quote. Every request stays inside the 8k window. The base model does this badly: it repeats searches and often uses all its turns without an answer. We trained it with Halo on its own attempts: supervised fine-tuning on its shortest correct traces, then two rounds of offline GRPO (reinforcement learning on scored groups of attempts), folding each LoRA into the weights between rounds. The reward is the evaluation score, minus penalties for no final answer, for reporting a problem in a clean contract and for extra turns. We made two changes to Halo. A turn mask lets offline GRPO train only the model's own turns of a multi-turn attempt, not the console output (`scripts/training/grpo/offline.py`). A `mean_center` advantage option removes the division by the spread of the group. The recipe and evaluation code are in `recipes/rlm/`.

## Result

Mean task score on 1,400 held-out contract questions (locked test + fresh splits, 8k- to 512k-token packages): **49.0 for base Mini, 73.1 for the tuned model** (points, 0 to 100). These are means over 3 seeds (17, 18 and 19), with one run per seed for each model. The setup is the RLM harness with an 8k window, low reasoning effort, temperature 0.6, top-p 0.95, one sample per question, and vLLM 0.35.0 on 1x H100. Both models use these settings, set in `recipes/rlm/evals/final/final_driver.py`. Reasoning has no separate cap in the contract eval: it counts inside each call's output limit (2,048 tokens per root turn, 1,024 per reader call, 2,048 for the answer). In the public suites, MMLU-Pro and OOLONG used an 8,192-token reasoning budget for every model. Repeats: 3 per model. Every contract row below is a 3-seed mean. The public-suite rows come from seed 17 only.

The 10-turn limit, the token limits and the 8k window are fixed constraints for a fast local model. With a 20-turn limit (seed 17), base Mini reaches 64.6, still below the tuned model at 10 turns (74.1), which finishes more questions in about half the turns. Report and per-question scores: `recipes/rlm/evals/turns20/`.

| Point | Base | Tuned |
|---|---:|---:|
| Locked test 8k–128k (600 q), overall mean | 50.1 | 73.3 |
| Locked test 512k (200 q), overall mean | 47.8 | 73.4 |
| Fresh 8k–128k (450 q), overall mean | 48.3 | 72.3 |
| Fresh 512k (150 q), overall mean | 48.2 | 74.5 |
| Locked test Find risks (C3) headline F1 (32k- and 128k-token packages) | 70.3 | 93.3 |
| Fresh Find risks (C3) headline F1 (32k- and 128k-token packages) | 63.0 | 97.0 |
| Find risks (C3) false flags on clean contracts (of 92, lower is better) | 0.7 | 0.0 |
| Runs that end with a final answer (% of 1,400 questions) | 68.7 | 99.5 |
| Compare documents (C6) false accusations on clean contracts (of 92, lower is better) | 3.3 | 9.3 |
| GSM8K / IFEval (seed 17) | 86.0 / 89.7 | 88.7 / 90.7 |
| MMLU-Pro / OOLONG coarse (8,192-token reasoning budget, seed 17) | 82.3\* / 52.5 | 83.6 / 53.8 |
| ContractNLI / CUAD / S-NIAH (seed 17) | 80.0 / 25.2 / 98.0 | 76.0 / 26.4 / 98.0 |

\*Two base MMLU-Pro items were not rerun and count as wrong, so base would be at most 82.9.

Replay demo of base and the tuned model on all 1,400 questions: https://huggingface.co/spaces/Arotte2/inkling2-mini-rlm-contracts-demo

## How to reproduce

```bash
MODEL=Arotte2/inkling2-mini-rlm-contracts SEED=17 bash recipes/rlm/eval_local.sh
```

This scores a model on one local GPU, with no Modal and no tokens. For base Mini, use `MODEL=thinkingmachines/Inkling-2-Mini`. We ran seeds 17, 18 and 19. The script installs vLLM 0.35.0 and the evaluation's requirements in their own venvs, downloads the eval data and checks its hashes, serves the model, runs the 1,400 contract questions and prints the summary. It takes about 30 minutes on 1x H100. We tested it once in the Halo image (`hopper-1.3.1`). `bash recipes/rlm/reproduce.sh evals` reruns every evaluation we ran, through Modal. The whole training chain is `MINI=<folder with the Inkling-2-Mini tokenizer> bash recipes/rlm/reproduce.sh all`. Training seed: 17. Every stage, seed and cost is in `recipes/rlm/REPRODUCE.md`.

## What it builds on

- Recursive Language Models (Zhang, Kraska, Khattab): the RLM reading setup
- Understanding R1-Zero-Like Training (Liu et al.): Dr. GRPO, basis of the mean_center advantage
- HuggingFaceH4/ultrachat_200k (train_sft, revision 8049631c, MIT): chat rows in SFT
- ZipLime/sec-8k-events (revision ac9d19a) and SEC EDGAR filings: contract text
- Public eval suites: GSM8K, IFEval, MMLU-Pro, ContractNLI, CUAD, OOLONG, S-NIAH
- vLLM 0.35 nightly: serving Inkling 2 Mini for sampling and evaluation

## Limits

- **Evaluation:** 3 seeds per model on the contract splits. The public suites were run once, at seed 17. The overall mean changed little between seeds, but the per-split Find risks (C3) headlines changed much more, base's most of all. Each seed is in `recipes/rlm/evals/final/seeds/seeds.md`.
- **Model choice:** M2 (after round 1) was the dev pick. M3, the submitted model, was chosen after the locked test results were seen.
- **Weak spots:**
  - Compare documents (C6) false accusations rose in round 2.
  - Find all fees (R2) stays below 50 F1.
  - ContractNLI fell.
  - OOLONG pairs is unusable for every model.
- **Running the scripts:** `eval_local.sh` runs anywhere with one GPU. The training and Modal scripts run on Modal, and their local-path constants must be pointed at the checkout.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Arotte, 2026-12-10
