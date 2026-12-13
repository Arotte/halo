# Turn cap 10 vs 20: base and M3, seed 17

Files: `scores_{base,m3}_{10,20}turns_seed17.csv` hold one row per question (split, question_id, task, package_tokens, score, status, root_turns); score is 0-1 per question (the means below are x100), status is final / turn_limit / root_context_limit, root_turns is the number of root model calls. The 10-turn files are the original seed-17 final eval. `compare.py` rebuilds this report from the traces; `modal_turns20.py` and `final_driver.py` ran the 20-turn eval.

Locked test + fresh splits, 1,400 questions, 8k-512k. Identical to the final eval (8k window, root 2048, reader 1024, answer 2048, low effort, temperature 0.6, top-p 0.95, seed 17, vLLM 0.35 on 1x H100) except the RLM root turn cap. 10-turn numbers are the original seed-17 final eval.

Missing traces (scored 0): Base@10 0, Base@20 0, M3@10 0, M3@20 0

## Overall

| Run | Mean score | FINAL | Turn-limit stops | Context-limit stops | Other | Mean root calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base@10 | 49.7 | 961 | 405 | 34 | 0 | 8.90 |
| Base@20 | 64.6 | 1200 | 24 | 176 | 0 | 10.99 |
| M3@10 | 74.1 | 1396 | 2 | 2 | 0 | 5.74 |
| M3@20 | 73.4 | 1393 | 0 | 7 | 0 | 5.81 |

## Split by how base ended at 10 turns

| Questions | n | Base@10 | Base@20 | M3@10 | M3@20 | M3@10 − Base@10 | M3@10 − Base@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base@10 reached FINAL | 961 | 72.4 | 68.1 | 75.8 | 74.5 | +3.4 | +7.7 |
| Base@10 hit the turn cap | 405 | 0.0 | 58.0 | 70.1 | 70.3 | +70.1 | +12.1 |
| Base@10 other stop (context limit etc.) | 34 | 0.0 | 43.3 | 75.3 | 77.3 | +75.3 | +32.0 |

Contribution to the overall gap (points of the 1,400-question mean):

| Questions | M3@10 − Base@10 | M3@10 − Base@20 | M3@20 − Base@20 |
| --- | ---: | ---: | ---: |
| Base@10 reached FINAL | +2.3 | +5.3 | +4.4 |
| Base@10 hit the turn cap | +20.3 | +3.5 | +3.6 |
| Base@10 other stop (context limit etc.) | +1.8 | +0.8 | +0.8 |

Base@10's 405 capped questions, at 20 turns: 330 final, 66 root_context_limit, 9 turn_limit; mean score there 71.2 when it now reaches FINAL.

## Questions where both runs reached FINAL

| Pair | n | first | second | diff |
| --- | ---: | ---: | ---: | ---: |
| M3@10 vs Base@10 | 960 | 75.9 | 72.5 | +3.4 |
| M3@10 vs Base@20 | 1197 | 73.6 | 75.3 | -1.7 |
| M3@20 vs Base@20 | 1198 | 72.5 | 75.4 | -2.9 |

## By split and length

| Block | n | Base@10 | Base@20 | M3@10 | M3@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test 8k-128k | 600 | 52.4 | 66.7 | 73.7 | 72.7 |
| test 512k | 200 | 48.9 | 60.6 | 75.1 | 74.1 |
| fresh 8k-128k | 450 | 46.5 | 66.4 | 72.6 | 72.9 |
| fresh 512k | 150 | 49.6 | 55.9 | 79.2 | 76.3 |
