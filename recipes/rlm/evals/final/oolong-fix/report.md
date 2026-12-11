# OOLONG fix: 8,192-token reasoning budget

**The budget fixed the blank answers in everything that was rerun. OOLONG coarse went from 4 to about 53 for all three models, with no meaningful difference between them. OOLONG pairs still does not work.** Base is missing 12 items (10 pairs, 2 MMLU-Pro) because the spending cap ran out.

## Scores

| Suite | | base | M2 | M3 |
| --- | --- | ---: | ---: | ---: |
| OOLONG coarse (50) | before | 4.0 | 4.0 | 4.0 |
| | **after** | **52.5** | **54.0** | **53.8** |
| OOLONG pairs, all 20 | before | 0.0 | 0.0 | 0.0 |
| | **after** | 10 of 20 run | **2.5** | **7.4** |
| OOLONG pairs, the 10 base finished | after | 9.5 | 3.1 | 9.9 |
| MMLU-Pro (299) | before | 61.9 | 65.6 | 64.9 |
| | **after** | **82.3** * | **83.3** | **83.6** |

\* Two base items were not rerun and still count as blank (wrong); base would be at most 82.9.

## Blank answers

| Suite | base | M2 | M3 |
| --- | ---: | ---: | ---: |
| OOLONG coarse | 48 -> 0 | 48 -> 0 | 48 -> 0 |
| OOLONG pairs | 20 -> 0 of 10 run | 20 -> 0 | 20 -> 0 |
| MMLU-Pro | 84 -> 2 (not rerun) | 71 -> 0 | 73 -> 0 |

## Why they were blank

Every blank was a single direct call that hit the suite's output limit (coarse 1,024 tokens, pairs 8,192, MMLU-Pro 512) while still reasoning; the limit counts reasoning. The documents fit the window, so the RLM loop was not involved. Low effort. Checked in all three models' request ledgers (`diag.py`).

## How the budget works (`budget.py`)

1. The same request as the final eval, with 8,192 output tokens.
2. A model that finishes by itself is left alone.
3. One still reasoning at 8,192 has its reasoning block closed and writes its answer, within the suite's original limit.

Same for all models: prompts, seed 17, low effort, temperature 0.6, top-p 0.95. Largest request was 22,594 tokens; server limit 32,768. The budget was fixed before the run and not tuned. vLLM's own thinking-budget option was not checked.

| Reached the budget | base | M2 | M3 |
| --- | ---: | ---: | ---: |
| OOLONG coarse | 17/50 | 17/50 | 14/50 |
| OOLONG pairs | 10/10 | 20/20 | 20/20 |
| MMLU-Pro (rerun items) | 0/82 | 3/71 | 0/73 |

## Reading the results

- **Coarse:** against base, M2 scored higher on 4 items and lower on 3; M3 higher on 7 and lower on 6. That is noise.
- **Pairs:** no model finished reasoning within 8,192 tokens. Many then wrote pair lists until the answer limit (base 2/10, M2 10/20, M3 13/20), often repeating pairs, and a few wrote prose instead of pairs. These scores should not be used to compare models.
- **The 10 pairs base finished are not a random half:** the rerun stopped on time, so its missing ones are the slower items.
- **MMLU-Pro:** only each model's blank items were rerun; the other answers are kept from the final eval. They had stopped by themselves within 512 tokens, so a larger limit should not change them.
- These scores are not comparable with runs at the old limits. One sample per question.

## Run and cost

- About $2.44 of the $2.75 approved, from container time at $5.50/h, rounded up. All Modal apps are stopped.
- Run 1 (`modal_fix_run1.py`) did base, with a 5-item check, and hit its 9-minute limit. Run 2 (`modal_fix.py`) did M2 and M3 in full; what was left was too little to finish base.
- Answers: `base|m2|m3/answers.jsonl`. Scores: `scores.json` (its base pairs score, 4.8, counts the 10 missing items as 0).
