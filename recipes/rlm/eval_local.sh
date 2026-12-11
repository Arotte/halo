#!/usr/bin/env bash
# Score one model on the RLM contract evaluation on this machine: one GPU, no Modal, no tokens.
#
#   MODEL=Arotte2/inkling2-mini-rlm-contracts SEED=17 bash recipes/rlm/eval_local.sh
#   MODEL=thinkingmachines/Inkling-2-Mini     SEED=17 bash recipes/rlm/eval_local.sh
#
# MODEL   a Hugging Face model id or a local folder (required)
# SEED    request seed; each model call gets SEED*1000 as in the final eval (default 17; we ran 17, 18 and 19)
# SPLITS  any of "test fresh dev" (default "test fresh": the locked test and fresh splits, 1,400 questions, 8k-512k)
# LIMIT   run only this many questions per split, spread over the size bins (default: all)
# OUT     result folder (default recipes/rlm/runs/<model name>-s<SEED>)
#
# It does what our final eval did on Modal, with the same code and settings:
#   1. installs vLLM 0.35.0 in its own venv (the Halo image's trainer env has no vLLM; VLLM_BIN=<path to a vllm
#      executable> uses another one) and the evaluation's requirements in a second venv, under RLM_EVAL_CACHE;
#   2. downloads the eval data from the Hugging Face dataset EVALSETS (test, fresh and dev contracts) and checks the
#      test and fresh folders against the sha256 the dataset records;
#   3. downloads the model and starts an OpenAI-compatible vLLM server on the local GPU (Inkling reasoning and tool
#      parsers, max-model-len 16384 as in the final contract eval);
#   4. runs the evaluation's RLM at the 8k-window settings (window 8192, root 2048, reader 1024, answer 2048,
#      conform-final), low reasoning effort, temperature 0.6, top-p 0.95, one sample per question;
#   5. scores every answer with the evaluation's scorer and prints the summary: overall mean, each task, each size
#      bin, Find risks (C3) headline and false flags, Compare documents (C6) false accusations and the FINAL rate.
#      OUT/summary.json holds the same numbers.
# On one H100 a full run (1,400 questions) takes about 20-25 minutes after setup.
set -euo pipefail

RLM=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${MODEL:-${1:-}}
[ -n "$MODEL" ] || { echo "Set MODEL to a Hugging Face model id or a local folder." >&2; exit 2; }
SEED=${SEED:-17}
SPLITS=${SPLITS:-"test fresh"}
LIMIT=${LIMIT:-}
WORKERS=${WORKERS:-64}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
EVALSETS=${EVALSETS:-Arotte2/inkling2-mini-rlm-contracts-evalsets}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.35.0}
CACHE=${RLM_EVAL_CACHE:-$HOME/.cache/rlm-eval}
SERVED=thinkingmachines/inkling-2-mini      # the name train_data/vllm_router.py asks for
OUT=${OUT:-$RLM/runs/$(basename "$MODEL")-s$SEED}
mkdir -p "$CACHE" "$OUT"
export HF_HUB_DISABLE_PROGRESS_BARS=1
log() { printf '[eval_local %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# 1. Environments.
if ! command -v uv >/dev/null 2>&1; then
  if [ ! -x "$CACHE/uv-env/bin/uv" ]; then
    log "installing uv"
    python3 -m venv "$CACHE/uv-env"
    "$CACHE/uv-env/bin/pip" install -q uv
  fi
  export PATH="$CACHE/uv-env/bin:$PATH"
fi
if [ -n "${VLLM_BIN:-}" ]; then
  VLLM=$VLLM_BIN
else
  VLLM=$CACHE/vllm-env/bin/vllm
  if [ ! -x "$VLLM" ]; then
    log "installing $VLLM_SPEC in $CACHE/vllm-env"
    uv venv -q --python 3.12 "$CACHE/vllm-env"
    uv pip install -q --python "$CACHE/vllm-env/bin/python" "$VLLM_SPEC"
  fi
fi
[ -x "$VLLM" ] || { echo "no vllm executable at $VLLM" >&2; exit 1; }
PY=$CACHE/eval-env/bin/python
if [ ! -x "$PY" ]; then
  log "installing the evaluation's requirements in $CACHE/eval-env"
  uv venv -q --python 3.12 "$CACHE/eval-env"
  (cd "$RLM/eval" && uv pip install -q --python "$PY" -r requirements.txt "huggingface_hub>=0.34")
fi

# 2. Eval data.
for split in $SPLITS; do
  if [ ! -f "$RLM/eval/data/contracts/$split/catalog.jsonl" ]; then
    log "downloading contracts/$split from $EVALSETS"
  fi
done
"$PY" - "$RLM" "$EVALSETS" $SPLITS <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
rlm, repo, splits = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
data = rlm / "eval" / "data"
need = [s for s in splits if not (data / "contracts" / s / "catalog.jsonl").exists()]
if need:
    snapshot_download(repo, repo_type="dataset", local_dir=data,
                      allow_patterns=[f"contracts/{s}/**" for s in need])
ref = json.loads(Path(hf_hub_download(repo, "data-sha256.json", repo_type="dataset")).read_text())
for s in splits:
    d = data / "contracts" / s
    if s not in ref:
        print(f"{s}: {sum(1 for p in d.rglob('*') if p.is_file())} files (no recorded hash)")
        continue
    rows = sorted((p.relative_to(d).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts)
    h = hashlib.sha256("".join(f"{x}  {p}\n" for p, x in rows).encode()).hexdigest()
    ok = h == ref[s]["folder_sha256"] and len(rows) == ref[s]["files"]
    print(f"{s}: {len(rows)} files, folder sha256 {h} {'matches' if ok else 'DOES NOT MATCH'} the record")
    if not ok:
        sys.exit(f"{s} differs from {repo}'s data-sha256.json")
EOF

# 3. Model and server.
if [ -d "$MODEL" ]; then
  MODEL_DIR=$(cd "$MODEL" && pwd)
else
  log "downloading $MODEL"
  MODEL_DIR=$("$PY" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$MODEL")
fi
log "starting vLLM ($("$VLLM" --version 2>/dev/null | tail -1)) on $MODEL_DIR"
"$VLLM" serve "$MODEL_DIR" --served-model-name "$SERVED" --port "$PORT" --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 360); do
  kill -0 $SERVER 2>/dev/null || { tail -40 "$OUT/vllm.log" >&2; echo "vLLM exited" >&2; exit 1; }
  "$PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=5)" \
    "http://localhost:$PORT/health" 2>/dev/null && break
  sleep 5
done
"$PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=5)" "http://localhost:$PORT/health" \
  || { echo "vLLM not healthy after 30 minutes; see $OUT/vllm.log" >&2; exit 1; }
log "server ready"

# 4. The evaluation's RLM, one split at a time.
for split in $SPLITS; do
  log "running $split (seed $SEED${LIMIT:+, $LIMIT questions})"
  rc=0
  "$PY" "$RLM/evals/final/final_driver.py" --work "$RLM" --tokenizer-dir "$MODEL_DIR" --what "$split" \
    --output "$OUT/$split" --url "http://localhost:$PORT" --workers "$WORKERS" --seed "$SEED" \
    ${LIMIT:+--limit "$LIMIT"} || rc=$?
  # 3: a few questions still failed after three tries; they count as 0.
  [ "$rc" -eq 0 ] || [ "$rc" -eq 3 ] || { echo "$split failed (exit $rc)" >&2; exit "$rc"; }
done

# 5. Score.
"$PY" "$RLM/score_local.py" "$OUT" --json "$OUT/summary.json"
log "done: $OUT"
