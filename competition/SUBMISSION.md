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

Inkling 2 Mini has to stay inside a 32k context to run locally, so it reads long contract packages as a recursive language model: the package sits in a Python console, and the model reads it through tool calls with an 8k window. The base model drives that console poorly. We post-trained it with Halo on its own traces: SFT on its shortest correct traces, then two rounds of offline GRPO on its own samples, folding each LoRA into the weights between rounds. The reward is the eval scorer's score, minus penalties for not finishing, for false flags on clean contracts and for extra turns. We made two changes to Halo. A turn mask lets offline GRPO train only the assistant turns of a multi-turn completion, not the console output (`scripts/training/grpo/offline.py`). A `mean_center` advantage option drops the division by the group's standard deviation. The recipe and eval code are in `recipes/rlm/`.

## Result

Mean task score on 1,400 held-out contract questions (locked test + fresh splits, 8k to 512k tokens): **49.7 for base Mini, 74.1 for the tuned model** (points, 0 to 100). RLM harness with an 8k window, low reasoning effort, temperature 0.6, top-p 0.95, seed 17, one sample per question, vLLM 0.35 nightly on 1x H100. Repeats: 1 per model.

| Point | Base | Tuned |
|---|---:|---:|
| Locked test 8k–128k (600 q), overall mean | 52.4 | 73.7 |
| Locked test 512k (200 q), overall mean | 48.9 | 75.1 |
| Fresh 8k–128k (450 q), overall mean | 46.5 | 72.6 |
| Fresh 512k (150 q), overall mean | 49.6 | 79.2 |
| Locked test Find risks (C3) headline F1 (32k+128k) | 65.2 | 91.2 |
| Fresh Find risks (C3) headline F1 (32k+128k) | 59.6 | 98.5 |
| Find risks (C3) false flags on clean contracts (of 92, lower is better) | 0 | 0 |
| Compare documents (C6) false accusations on clean contracts (of 92, lower is better) | 4 | 9 |
| GSM8K / IFEval | 86.0 / 89.7 | 88.7 / 90.7 |
| MMLU-Pro / OOLONG coarse (8,192-token reasoning budget) | 82.3\* / 52.5 | 83.6 / 53.8 |
| ContractNLI / CUAD / S-NIAH | 80.0 / 25.2 / 98.0 | 76.0 / 26.4 / 98.0 |

\*Two base MMLU-Pro items were not rerun and count as wrong, so base would be at most 82.9.

## How to reproduce

```bash
bash recipes/rlm/reproduce.sh evals
```

This runs the evaluation on 1x H100 through Modal, in about 135 minutes. The whole training chain is `MINI=<folder with the Inkling-2-Mini tokenizer> bash recipes/rlm/reproduce.sh all`. Training seed: 17. Every stage, seed and cost is in `recipes/rlm/REPRODUCE.md`.

## What it builds on

- Recursive Language Models (Zhang, Kraska, Khattab): the RLM reading setup
- Understanding R1-Zero-Like Training (Liu et al.): Dr. GRPO, basis of the mean_center advantage
- HuggingFaceH4/ultrachat_200k (train_sft, revision 8049631c, MIT): chat rows in SFT
- ZipLime/sec-8k-events (revision ac9d19a) and SEC EDGAR filings: contract text
- Public eval suites: GSM8K, IFEval, MMLU-Pro, ContractNLI, CUAD, OOLONG, S-NIAH
- vLLM 0.35 nightly: serving Inkling 2 Mini for sampling and evaluation

## Limits

- **Evaluation:** one seed per model, and seed noise on dev is large.
- **Model choice:** M2 (after round 1) was the dev pick. M3, the submitted model, was chosen after the locked test results were seen.
- **Weak spots:**
  - Compare documents (C6) false accusations rose in round 2.
  - Find all fees (R2) stays below 50 F1.
  - ContractNLI fell.
  - OOLONG pairs is unusable for every model.
- **Running the scripts:** they run on Modal. Their local-path constants must be pointed at the checkout.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Arotte, 2026-12-10
