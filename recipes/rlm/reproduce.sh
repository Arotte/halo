#!/usr/bin/env bash
# Inkling-2-Mini RLM contracts: the whole recipe, in the order it ran (see REPRODUCE.md).
#
#     bash recipes/rlm/reproduce.sh all          # every stage, one after another
#     bash recipes/rlm/reproduce.sh <stage>      # one stage: data s0 sft r1 r2 evals
#
# Run from the repository root, with the Modal CLI logged in and Python 3.12+ with recipes/rlm/eval/requirements.txt.
# MINI is a folder with Inkling-2-Mini's tokenizer.json and chat_template.jinja.
# The Modal apps read local paths from constants at their top (WORK, TOKENIZER, HERE, SMOKE): point them at this
# checkout (WORK=recipes/rlm, SMOKE=modal_smoke) before the first run. Every `modal run` here waits until its stage
# ends; the runs that made M3 used --detach and the same functions.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RLM="$ROOT/recipes/rlm"
MINI="${MINI:?set MINI to a folder with the Inkling-2-Mini tokenizer.json}"
OUT="$RLM/train_data/out"
IDS="$RLM/ids"

data() {   # CPU, no cost. Seeds: build 20261209, chat 17, pick 17.
  cd "$RLM"
  python -m train_data.sources --since 2026-09-30 --through 2026-12-09 --max-sources 400 \
    --cache .cache/edgar --output train_data/corpus-400       # EX-10 from the mirror, EX-3/EX-4 from sec.gov
  python -m train_data.build --sources train_data/corpus-400/edgar_manifest.jsonl \
    --tokenizer "$MINI/tokenizer.json" --out eval/data/contracts/train --n 240
  python -m train_data.guard check --train eval/data/contracts/train --out "$OUT/guard.json"
  python -m train_data.chat --out "$OUT/chat-3000.jsonl" --n 3000   # HuggingFaceH4/ultrachat_200k, train_sft
}

s0() {     # base Mini samples the train split on 1x H100: 4 low-effort runs per question, seed 17, temperature 1.0,
           # then 3-4 more (seed 18) for questions with no pass yet. ~5,800 GPU-s, ~$8.5.
  cd "$ROOT/modal_smoke"
  modal run rollout_base.py::main
  modal run rollout_base.py::main --output s0b-base --seed 18 --efforts "low low low" \
    --only-ids "$IDS/ids-need.txt" --extra-ids "$IDS/ids-r2c6.txt" --extra-efforts "low low low low" --limit-min 75
  mkdir -p "$OUT/s0-base" "$OUT/s0b-base"
  modal volume get --force halo-runs /rollouts/s0-base/traces.jsonl "$OUT/s0-base/traces.jsonl"
  modal volume get --force halo-runs /rollouts/s0b-base/traces.jsonl "$OUT/s0b-base/traces.jsonl"
}

sft() {    # SFT rows (15,084 contract turns + 2,662 chat rows), LoRA r16/alpha 32 on 1x H200 (~$11.8),
           # fold checkpoint-120 into the base -> M1, dev gate base vs M1 (~$1.4).
  cd "$RLM"
  python -m train_data.pick --traces "$OUT/s0-base/traces.jsonl" "$OUT/s0b-base/traces.jsonl" \
    --chat "$OUT/chat-3000.jsonl" --out "$OUT/sft-v2"
  python -m train_data.guard check --train eval/data/contracts/train --rows "$OUT/sft-v2/sft.jsonl"
  modal volume put --force halo-runs "$OUT/sft-v2/sft.jsonl" /data/sft-v2/sft.jsonl
  cd "$ROOT"
  modal run recipes/rlm/modal_sft.py::prep
  modal run recipes/rlm/modal_sft.py::train
  modal run recipes/rlm/modal_e1.py::fold
  modal run recipes/rlm/modal_e1.py::gate
  python recipes/rlm/score_e1.py
}

r1() {     # GRPO round 1 over M1: M1 samples 550 questions x 8 (low, seed 21, temperature 1.0; ~$4.5), groups,
           # offline GRPO on 1x H200 (dr_grpo, z_norm, seed 17; ~$14.7), fold checkpoint-268 into M1 -> M2, dev gate.
  cd "$RLM"
  python -m train_data.grpo questions --traces "$OUT/s0-base/traces.jsonl" "$OUT/s0b-base/traces.jsonl" \
    --exclude "$IDS/t1-heldout-ids.txt" --n 550 --out "$OUT/r1-questions.txt"   # the list used: ids/r1-questions.txt
  cd "$ROOT/modal_smoke"
  modal run rollout_base.py::main --model-dir /models/merged/M1 --output s1-m1 --seed 21 \
    --efforts "low low low low low low low low" --only-ids "$IDS/r1-questions.txt"
  mkdir -p "$OUT/s1-m1"
  modal volume get --force halo-runs /rollouts/s1-m1/traces.jsonl "$OUT/s1-m1/traces.jsonl"
  cd "$RLM"
  python -m train_data.grpo groups --traces "$OUT/s1-m1/traces.jsonl" --reasoning --out "$OUT/grpo-r1"
  python -m train_data.guard check --train eval/data/contracts/train --rows "$OUT/grpo-r1/grpo.jsonl"
  modal volume put --force halo-runs "$OUT/grpo-r1/grpo.jsonl" /data/grpo-r1/grpo.jsonl
  cd "$ROOT"
  modal run recipes/rlm/modal_grpo.py::prep_main
  modal run recipes/rlm/modal_grpo.py::train_main
  modal run recipes/rlm/modal_e2.py::fold --adapter /runs/checkpoints/t2-grpo-r1/checkpoint-268
  modal run recipes/rlm/modal_e2.py::gate
  python recipes/rlm/score_e2.py
}

r2() {     # GRPO round 2 over M2 as one chain: M2 samples ids/r2-questions.txt x 8 (low, seed 23), groups
           # (groups_r2.py), offline GRPO (mean_center, 1.5x best-completion push, seed 17), fold -> M3, dev gate. ~$18.4.
  cd "$ROOT"
  modal run recipes/rlm/modal_r2.py --ids "$IDS/r2-questions.txt"
  python recipes/rlm/score_e3.py
}

evals() {  # M2 vs M3 dev check at seed 18 (~$0.95), final eval of base/M2/M3 on test, fresh and the public suites
           # (seed 17, low, temperature 0.6, top-p 0.95; ~$9.0), OOLONG/MMLU-Pro rerun with a reasoning budget (~$2.4).
  cd "$ROOT"
  # The locked test and fresh splits are not in git: they come from the private dataset repo.
  hf download Arotte2/inkling2-mini-rlm-contracts-evalsets --repo-type dataset \
    --include "contracts/test/*" "contracts/fresh/*" --local-dir recipes/rlm/eval/data
  modal run recipes/rlm/evals/seed2/modal_seed2.py::gate --tags "m2 m3"
  python recipes/rlm/evals/seed2/score_seed2.py
  python recipes/rlm/evals/final/hash_data.py      # test and fresh must match evals/final/data-sha256.json
  modal run recipes/rlm/evals/final/modal_final.py
  python recipes/rlm/evals/final/score_final.py
  modal run recipes/rlm/evals/final/oolong-fix/modal_fix.py
  python recipes/rlm/evals/final/oolong-fix/score_fix.py
  # Seeds 18 and 19 of the contract eval for base and M3 (~$8), then the three-seed table (evals/final/seeds/seeds.md).
  modal run recipes/rlm/evals/final/seeds/modal_seeds.py
  python recipes/rlm/evals/final/seeds/aggregate.py
}

case "${1:-all}" in
  all) data; s0; sft; r1; r2; evals ;;
  data|s0|sft|r1|r2|evals) "$1" ;;
  *) echo "usage: bash recipes/rlm/reproduce.sh [all|data|s0|sft|r1|r2|evals]" >&2; exit 2 ;;
esac
