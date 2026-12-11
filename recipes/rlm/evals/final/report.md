# Final eval: base vs M2 vs M3

Evaluation's RLM at 8k-window settings (window 8192, root 2048, reader 1024, answer 2048, conform-final), low effort, seed 17, temperature 0.6, top-p 0.95, one sample per question, vLLM 0.35 nightly on 1x H100. Reader and root are the same model.

## test split

### test 8k-128k

| Metric | base | m2 | m3 |
| --- | ---: | ---: | ---: |
| Questions answered | 600/600 | 600/600 | 600/600 |
| **C3 headline** (mean C3 micro F1, 32k + 128k) | 65.2 | 94.6 | 91.2 |
| **Overall mean** | 52.4 | 71.4 | 73.7 |
| R1 mean score | 87.5 | 95.8 | 96.7 |
| R2 mean score | 24.2 | 45.4 | 45.4 |
| C1 mean score | 59.2 | 60.8 | 66.7 |
| C3 mean score | 58.6 | 93.3 | 92.4 |
| C6 mean score | 32.5 | 61.7 | 67.5 |
| R2 micro F1 | 31.5 | 45.2 | 45.8 |
| C3 micro F1 | 64.7 | 90.7 | 89.6 |
| C3 false flags (clean contracts) | 0/39 | 0/39 | 0/39 |
| C6 false accusations (clean contracts) | 3/39 | 2/39 | 5/39 |
| FINAL rate | 71.0 | 99.3 | 99.8 |
| Turn-limit stops | 167 | 3 | 0 |
| Context-limit stops | 7 | 1 | 1 |
| Mean root calls | 8.94 | 6.12 | 5.71 |

### test 512k

| Metric | base | m2 | m3 |
| --- | ---: | ---: | ---: |
| Questions answered | 200/200 | 200/200 | 200/200 |
| **C3 headline** (mean C3 micro F1, 512k) | 61.2 | 86.6 | 94.4 |
| **Overall mean** | 48.9 | 70.8 | 75.1 |
| R1 mean score | 85.0 | 95.0 | 97.5 |
| R2 mean score | 24.6 | 44.7 | 51.1 |
| C1 mean score | 57.5 | 75.0 | 75.0 |
| C3 mean score | 62.6 | 91.9 | 94.2 |
| C6 mean score | 15.0 | 47.5 | 57.5 |
| R2 micro F1 | 30.3 | 45.9 | 50.2 |
| C3 micro F1 | 61.2 | 86.6 | 94.4 |
| C3 false flags (clean contracts) | 0/13 | 0/13 | 0/13 |
| C6 false accusations (clean contracts) | 0/13 | 1/13 | 1/13 |
| FINAL rate | 69.0 | 97.0 | 99.0 |
| Turn-limit stops | 52 | 4 | 1 |
| Context-limit stops | 10 | 2 | 1 |
| Mean root calls | 8.88 | 6.64 | 6.01 |

### test: mean score by bin

| Bin | Task | base | m2 | m3 |
| --- | --- | ---: | ---: | ---: |
| 8k | R1 | 90.0 | 92.5 | 95.0 |
| 8k | R2 | 21.1 | 50.6 | 51.1 |
| 8k | C1 | 55.0 | 57.5 | 65.0 |
| 8k | C3 | 51.4 | 85.8 | 90.3 |
| 8k | C6 | 30.0 | 65.0 | 72.5 |
| 8k | all | 49.5 | 70.3 | 74.8 |
| 32k | R1 | 85.0 | 97.5 | 95.0 |
| 32k | R2 | 21.0 | 44.4 | 44.6 |
| 32k | C1 | 60.0 | 57.5 | 72.5 |
| 32k | C3 | 65.4 | 95.7 | 91.9 |
| 32k | C6 | 40.0 | 60.0 | 75.0 |
| 32k | all | 54.3 | 71.0 | 75.8 |
| 128k | R1 | 87.5 | 97.5 | 100.0 |
| 128k | R2 | 30.5 | 41.3 | 40.4 |
| 128k | C1 | 62.5 | 67.5 | 62.5 |
| 128k | C3 | 58.8 | 98.3 | 95.0 |
| 128k | C6 | 27.5 | 60.0 | 55.0 |
| 128k | all | 53.4 | 72.9 | 70.6 |
| 512k | R1 | 85.0 | 95.0 | 97.5 |
| 512k | R2 | 24.6 | 44.7 | 51.1 |
| 512k | C1 | 57.5 | 75.0 | 75.0 |
| 512k | C3 | 62.6 | 91.9 | 94.2 |
| 512k | C6 | 15.0 | 47.5 | 57.5 |
| 512k | all | 48.9 | 70.8 | 75.1 |

## fresh split

### fresh 8k-128k

| Metric | base | m2 | m3 |
| --- | ---: | ---: | ---: |
| Questions answered | 450/450 | 450/450 | 450/450 |
| **C3 headline** (mean C3 micro F1, 32k + 128k) | 59.6 | 93.0 | 98.5 |
| **Overall mean** | 46.5 | 70.1 | 72.6 |
| R1 mean score | 74.4 | 92.2 | 97.8 |
| R2 mean score | 26.0 | 49.6 | 48.1 |
| C1 mean score | 51.1 | 57.8 | 57.8 |
| C3 mean score | 53.4 | 92.0 | 96.0 |
| C6 mean score | 27.8 | 58.9 | 63.3 |
| R2 micro F1 | 32.6 | 49.4 | 47.8 |
| C3 micro F1 | 52.5 | 91.2 | 94.2 |
| C3 false flags (clean contracts) | 0/30 | 1/30 | 0/30 |
| C6 false accusations (clean contracts) | 0/30 | 2/30 | 3/30 |
| FINAL rate | 66.0 | 99.6 | 99.8 |
| Turn-limit stops | 146 | 1 | 1 |
| Context-limit stops | 7 | 1 | 0 |
| Mean root calls | 8.90 | 6.05 | 5.55 |

### fresh 512k

| Metric | base | m2 | m3 |
| --- | ---: | ---: | ---: |
| Questions answered | 150/150 | 150/150 | 150/150 |
| **C3 headline** (mean C3 micro F1, 512k) | 70.5 | 97.3 | 90.1 |
| **Overall mean** | 49.6 | 75.4 | 79.2 |
| R1 mean score | 86.7 | 100.0 | 100.0 |
| R2 mean score | 31.2 | 44.5 | 44.0 |
| C1 mean score | 53.3 | 80.0 | 83.3 |
| C3 mean score | 56.7 | 95.8 | 95.3 |
| C6 mean score | 20.0 | 56.7 | 73.3 |
| R2 micro F1 | 44.4 | 45.1 | 43.4 |
| C3 micro F1 | 70.5 | 97.3 | 90.1 |
| C3 false flags (clean contracts) | 0/10 | 0/10 | 0/10 |
| C6 false accusations (clean contracts) | 1/10 | 2/10 | 0/10 |
| FINAL rate | 66.7 | 97.3 | 100.0 |
| Turn-limit stops | 40 | 1 | 0 |
| Context-limit stops | 10 | 3 | 0 |
| Mean root calls | 8.77 | 6.49 | 6.01 |

### fresh: mean score by bin

| Bin | Task | base | m2 | m3 |
| --- | --- | ---: | ---: | ---: |
| 8k | R1 | 70.0 | 83.3 | 93.3 |
| 8k | R2 | 23.6 | 51.4 | 51.6 |
| 8k | C1 | 40.0 | 53.3 | 50.0 |
| 8k | C3 | 41.7 | 93.3 | 92.4 |
| 8k | C6 | 33.3 | 46.7 | 63.3 |
| 8k | all | 41.7 | 65.6 | 70.1 |
| 32k | R1 | 70.0 | 96.7 | 100.0 |
| 32k | R2 | 28.9 | 45.1 | 48.2 |
| 32k | C1 | 43.3 | 60.0 | 56.7 |
| 32k | C3 | 61.8 | 86.0 | 98.9 |
| 32k | C6 | 33.3 | 56.7 | 50.0 |
| 32k | all | 47.5 | 68.9 | 70.7 |
| 128k | R1 | 83.3 | 96.7 | 100.0 |
| 128k | R2 | 25.5 | 52.4 | 44.6 |
| 128k | C1 | 70.0 | 60.0 | 66.7 |
| 128k | C3 | 56.7 | 96.7 | 96.7 |
| 128k | C6 | 16.7 | 73.3 | 76.7 |
| 128k | all | 50.4 | 75.8 | 76.9 |
| 512k | R1 | 86.7 | 100.0 | 100.0 |
| 512k | R2 | 31.2 | 44.5 | 44.0 |
| 512k | C1 | 53.3 | 80.0 | 83.3 |
| 512k | C3 | 56.7 | 95.8 | 95.3 |
| 512k | C6 | 20.0 | 56.7 | 73.3 |
| 512k | all | 49.6 | 75.4 | 79.2 |

## Public suites

### score (answered/eligible)

| Metric | base | m2 | m3 |
| --- | ---: | ---: | ---: |
| gsm8k | 86.0 (300/300) | 86.7 (300/300) | 88.7 (300/300) |
| ifeval | 89.7 (300/300) | 90.3 (300/300) | 90.7 (300/300) |
| mmlu_pro | 61.9 (299/299) | 65.6 (299/299) | 64.9 (299/299) |
| contractnli | 80.0 (100/100) | 73.0 (100/100) | 76.0 (100/100) |
| cuad | 25.2 (50/50) | 26.2 (50/50) | 26.4 (50/50) |
| oolong_trec_coarse | 4.0 (50/50) | 4.0 (50/50) | 4.0 (50/50) |
| oolong_pairs | 0.0 (20/20) | 0.0 (20/20) | 0.0 (20/20) |
| s_niah | 98.0 (50/50) | 100.0 (50/50) | 98.0 (50/50) |

## Notes

- Model choice: on the dev data M2 was kept over M3, because M3 falsely accused clean contracts on C6 (11/54 over two seeds, against 0/54 for M2), although M3's C3 headline and overall mean were higher.
- All 1,400 contract questions (test + fresh, 8k-512k): overall mean base 49.7, M2 71.3, M3 74.1. M3 - M2 = +2.8 points, 95% interval +0.7 to +4.9 (bootstrap over packages); on test or fresh alone the interval includes 0. It covers question sampling only, not seed variation. C6 false accusations over all sizes: base 4/92, M2 7/92, M3 9/92. C3 false flags: 0/92, 1/92, 0/92.
- One seed per model: small differences are within noise. Choosing between M2 and M3 from these results uses the locked test for model selection.
- OOLONG is uninformative: 68 of its 70 answers are blank for every model. MMLU-Pro is also held down: 84 / 71 / 73 of 299 answers are blank (base / M2 / M3). In M2's request log the blank answers hit the suite's output limit while still reasoning; base and M3 were not checked request by request. The 8 Dec base run scored about the same (2.0 coarse, 0.0 pairs, 62.5 MMLU-Pro).
- train_data.rollout refuses test and fresh (training guard). This run called its question-runner directly, for evaluation only.
- Suites use halo_eval's own settings (32k window for the document suites), not the 8k window.
- Data hashed before the run (2026-12-11T08:56:38+00:00): test folder sha256 `611080102a7eaf634671857cf799b5a9ac53db146e97741b752c664c7ec9a484` (166 files), fresh folder sha256 `3654fa91d75688cb7358307bc693224524894e9418bb7db0288d7b53bdb37374` (125 files). Per-file hashes: data-sha256.txt.

- GPU cost: about $8.96 (cap $35), from heartbeats at $5.50/h, rounded up. State: done.

