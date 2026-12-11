# Final contract eval over three seeds: base vs M3

Locked test + fresh splits, 1,400 questions each run, 8k-512k. Same settings for every run: the evaluation's RLM at the 8k-window settings, low effort, temperature 0.6, top-p 0.95, one sample per question, vLLM 0.35.0 on 1x H100. Only the request seed changes (seed x 1000). Seed 17 is the original final eval (../report.md).

| Metric | Base s17 | Base s18 | Base s19 | M3 s17 | M3 s18 | M3 s19 | Base mean ± sd | M3 mean ± sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 1,400 questions, overall mean | 49.7 | 48.5 | 48.8 | 74.1 | 72.3 | 72.9 | 49.0 ± 0.6 | 73.1 ± 0.9 |
| Test 8k-128k (600 q), overall mean | 52.4 | 48.9 | 49.1 | 73.7 | 74.4 | 71.7 | 50.1 ± 2.0 | 73.3 ± 1.4 |
| Test 512k (200 q), overall mean | 48.9 | 47.4 | 47.0 | 75.1 | 72.0 | 73.1 | 47.8 ± 1.0 | 73.4 ± 1.6 |
| Fresh 8k-128k (450 q), overall mean | 46.5 | 48.8 | 49.6 | 72.6 | 69.5 | 74.8 | 48.3 ± 1.6 | 72.3 ± 2.6 |
| Fresh 512k (150 q), overall mean | 49.6 | 47.4 | 47.7 | 79.2 | 72.7 | 71.6 | 48.2 ± 1.2 | 74.5 ± 4.1 |
| Test Find risks (C3) headline F1 (32k+128k) | 65.2 | 76.5 | 69.4 | 91.2 | 94.8 | 94.0 | 70.3 ± 5.7 | 93.3 ± 1.9 |
| Fresh Find risks (C3) headline F1 (32k+128k) | 59.6 | 55.0 | 74.5 | 98.5 | 94.6 | 97.8 | 63.0 ± 10.2 | 97.0 ± 2.1 |
| Find risks (C3) false flags, clean contracts (of 92) | 0 | 0 | 2 | 0 | 0 | 0 | 0.7 ± 1.2 | 0.0 ± 0.0 |
| Compare documents (C6) false accusations, clean contracts (of 92) | 4 | 4 | 2 | 9 | 12 | 7 | 3.3 ± 1.2 | 9.3 ± 2.5 |
| FINAL rate (%) | 68.6 | 69.1 | 68.2 | 99.7 | 99.6 | 99.4 | 68.7 ± 0.5 | 99.5 ± 0.2 |

sd is the sample standard deviation over the three seeds.
