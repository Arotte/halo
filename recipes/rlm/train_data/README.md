# train_data: how the training data is made

This folder makes all the training data for Inkling 2 Mini as a long-contract RLM agent:
the SFT warmup data and the data for each offline GRPO round. It reuses the evaluation code in `eval/` (package builder, RLM agent, scorer, contamination
audit) and never changes it. The plain-language description is
`training-data-ste.md` in the project files; this page is the reference for the code.

Run every command from the repository root. Python 3.12+, with `pip install -r eval/requirements.txt`.

## The pipeline

| Step | Command | Needs | Output |
|---|---|---|---|
| 0. Freeze the eval data | `python -m train_data.guard freeze` | nothing | `train_data/eval-hashes.json` (committed) |
| 1. Collect distractor filings | `python -m train_data.sources --since 2026-09-30 --max-sources 400 --cache .cache/edgar --output train_data/corpus` | huggingface.co, www.sec.gov, curl, pyarrow | `train_data/corpus/edgar_manifest.jsonl` + texts |
| 2. Build the train split | `python -m train_data.build --sources train_data/corpus/edgar_manifest.jsonl --tokenizer MINI/tokenizer.json --out eval/data/contracts/train --n 240` | Mini tokenizer | 240 packages, 1,200 questions |
| 3. Check for leaks | `python -m train_data.guard check --train eval/data/contracts/train --out train_data/out/guard.json` | nothing | must print `"result": "pass"` |
| 4. Sample base Mini | `python -m train_data.rollout --url http://VLLM:8000 --tokenizer-dir MINI --output train_data/out/s0-base` | a vLLM server with Mini (GPU) | `traces.jsonl`, 4 scored traces per question |
| 5. General chat rows | `python -m train_data.chat --out train_data/out/chat.jsonl --n 2000` | huggingface.co, `datasets` | `chat.jsonl` |
| 6. Pick the SFT rows | `python -m train_data.pick --traces train_data/out/s0-base/traces.jsonl --chat train_data/out/chat.jsonl --out train_data/out/sft-v1` | nothing | `sft.jsonl`, `stats.json` |
| 7. Check the rows | `python -m train_data.guard check --train eval/data/contracts/train --rows train_data/out/sft-v1/sft.jsonl` | nothing | must pass |

Then, for each GRPO round (N = 1, 2, ...), with the newest merged model on the vLLM server:

| Step | Command | Needs | Output |
|---|---|---|---|
| G1. Choose questions | `python -m train_data.grpo questions --traces <the current model's latest traces.jsonl> --out train_data/out/rN-questions.txt --n 550` | nothing | partly-right questions first, then never-right ones |
| G2. Sample 8 runs each | `python -m train_data.rollout --url http://VLLM:8000 --tokenizer-dir MINI --only-ids train_data/out/rN-questions.txt --efforts low low low low low low low low --output train_data/out/rN` | vLLM (GPU) | `traces.jsonl`, every run scored |
| G3. Write the groups | `python -m train_data.grpo groups --traces train_data/out/rN/traces.jsonl --out train_data/out/grpo-rN` | nothing | `grpo.jsonl` (Halo `prompt`, `completions`, `rewards`), `stats.json` |
| G4. Check the rows | `python -m train_data.guard check --train eval/data/contracts/train --rows train_data/out/grpo-rN/grpo.jsonl` | nothing | must pass |

For round 1, G1 can use the base model's step-4 traces (free), or traces of the SFT model on all
train questions (closer to the model being trained, about 3 more GPU hours). Later rounds use the
previous round's G2 traces.
Steps 0 to 3, 5 to 7, G1, G3 and G4 cost nothing. Only steps 4 and G2 need a GPU (about 3 hours
on one H100 for 1,200 questions x 4 runs, or 550 questions x 8 runs).

## What makes the data different from the evaluation

The evaluation generator (`eval/halo_eval/build/contracts/tasks.py`) has 6 risk types with 2
sentences each, one contract type and one wording per question. Dev, test and fresh all use
it. Training uses `train_data/bank.py` instead:

- new sentences for the 6 evaluation risk types, and none of the evaluation's own sentences;
- 6 more risk types (deposit, cancellation channel, trial conversion, one-sided changes, late
  fees, entry without notice), and near-miss permitted clauses (for example a 14-day opt-out);
- a playbook that changes per package (the evaluation always shows the same 6 rules);
- 8 contract types: subscription, lease, gym, phone, freelance, software, storage, energy,
  each with its own parties, fees and permissions;
- 3 question wordings per task;
- 5 lengths (8k, 16k, 32k, 64k, 128k) and distractors from EX-10, EX-3 and EX-4 filings.

The answers keep the evaluation's format, so `halo_eval.scoring.contracts` scores them
unchanged. A new sentence is matched only when the model quotes it whole; the evaluation
scorer's partial-quote rules are written for the evaluation sentences.

## Keeping the evaluation out

- `sources.py` refuses every filing in the evaluation corpus, every filing from an issuer
  family in it, and exact or near duplicates of its documents, whatever the filing date. It may
  use filings from before the Mini release (the evaluation does not): a distractor never holds
  an answer, so the date does not matter for training. It collects week by week, newest first,
  up to `--max-sources` filings, and prints how many exhibits each filter dropped.
- Exhibit types: EX-10 (material contracts) text comes from the mirror. The mirror lists EX-3
  (charters, bylaws) and EX-4 (indentures, notes, warrants) with no text, so `sources.py`
  downloads them from sec.gov at the mirror's URL (cached under `--cache`/sec, at most about
  6 requests per second), keeps the HTML's sha256 and converts it to text. The same length,
  legal-heading and exclusion rules apply. Set a User-Agent with a contact address through
  `--sec-user-agent` or `HALO_SEC_USER_AGENT`, as SEC asks; `--no-sec-download` skips them.
  The manifest marks each source's `text_source` as `mirror` or `sec.gov download`.
- `guard.py check` fails on any change to dev, test or fresh since `freeze`, on any match in
  the evaluation's contamination audit (exact text, source ID, near duplicate) against dev,
  test, fresh, everyday and the external suites, and on any evaluation sentence in a training
  package or row.
- `rollout.py` refuses the test and fresh splits; `pick.py` refuses traces from any split but train.

## Rollouts and rows

`rollout.py` runs the evaluation's own RLM with the 8k-window settings of the 9 Dec dev run
(window 8192, root 2048, reader 1024, answer 2048, numbers conformed). The default
`--efforts low low low low` gives 4 low-effort samples per question, each with its own seed, at
temperature 1.0. Low effort, because in the 9 Dec smoke test high effort scored half as well
(most traces ran out of turns) at nearly twice the tokens. `vllm_router.py` points the evaluation's router at the vLLM server; the
reasoning effort goes to the chat template, and the reasoning text is saved per turn.

`pick.py` keeps fully correct traces that ended with FINAL and have at most one console error,
keeps the 2 shortest per question, repeats rows of tasks under a fifth of the data (abstains
first), and adds chat rows. Its `stats.json` gives the pass rate by effort, task, length and
contract type.

Two row formats:
- `turns` (default): one row per assistant turn, with that turn's reasoning. Train with
  `train_on_last_assistant_only: true`. It matches inference, where earlier reasoning is not
  in the context. About 5 rows per trace.
- `trace`: one row per trace, whole conversation, no reasoning. About 4x fewer tokens.

## GRPO groups and the reward

`grpo.py groups` writes one row per question: `prompt` (system and question), `completions`
(each run's messages after the question, console output included), `rewards`, and the
`tools` and `reasoning_effort` columns. Halo makes the group-relative advantages itself
(`advantage_method`) and drops groups whose rewards are all equal; `groups` already skips them.

Reward of one run: the evaluation scorer's task score (0 to 1), minus 0.5 if it did not end with
FINAL, minus 0.5 for a false flag on a clean contract (a C3 risk where none applies, a C6
override where none exists), minus 0.02 for each root turn above 5.

A completion holds console output, and Halo's offline GRPO trains every completion token as
shipped. Train on these groups only with the masking patch from the training plan.

## Tests

    HALO_MINI_TOKENIZER=PATH/mini-tokenizer python -m unittest discover -s train_data/tests -t .

Without `HALO_MINI_TOKENIZER` the build test is skipped.
