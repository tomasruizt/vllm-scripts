#!/bin/bash
# Run 28: sensitivity of PR #1523 to --total-seq-len. Offline training, main (--loader-slots 0) vs PR (default 4),
# at 8K, 16K, 32K and 64K tokens per batch, 2 repeats, about 4M tokens per run. 4 GPUs: each wave runs main and PR
# side by side, so both see the same host load. Usage: [LENS="65536"] [SERIAL_REPS=1] run28.sh <out_dir>
# SERIAL_REPS=1 runs one main/PR pair at a time: two main loaders at 64K need ~400 GB of /dev/shm.
# SCALE_ANCHORS=1 sets --max-anchors to 768 per 64K tokens. MAIN_MAX_LEN skips main above that length. LENS is comma separated.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8901
BRANCH=$ROOT/slots-branch
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src
DATA20=$ROOT/data/tutorial_regen_2000
HS=$HS_ROOT/run28
TOKENS_PER_RUN=$((60 * 65536))
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
start_gpu_monitor "$D/gpu.csv"

hidden_states() {
  mkdir -p "$D/vllm"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} start_extract_server $PORT "$HS_ROOT/run28-server" "$D/vllm"
  wait_health $PORT 1200
  rm -rf "${HS:?}"
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run28-server"
  log_elapsed "hidden states ready: $(du -sh "$HS" | cut -f1)"
}

train() {  # train <name> <loader_slots> <total_seq_len> <gpu>
  [ "$2" != 0 ] || [ "$3" -le "${MAIN_MAX_LEN:-1048576}" ] || return 0  # main's loader needs ~3 GB of /dev/shm per 1K tokens
  mkdir -p "$D/$1"
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$4 PYTHONPATH=$BRANCH_PATH METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --total-seq-len "$3" --data-path "$DATA20" \
    --hidden-states-path "$HS" --on-missing raise --train-data-ratio 0.99 --save-path "$D/$1/ckpt" \
    --log-dir "$D/$1/logs" --epochs 1 --max-steps $((TOKENS_PER_RUN / $3)) ${SCALE_ANCHORS:+--max-anchors $(($3 * 768 / 65536))} --log-freq 1 --loader-slots "$2" \
    > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
}

wave() {  # wave <total_seq_len> <gpu_shift>: main and PR, 2 repeats, on 4 GPUs at once
  local len=$1
  local s=$2
  train "len$len-main-r1" 0 "$len" "${GPUS[$(( s % 4 ))]}" &
  train "len$len-pr-r1" 4 "$len" "${GPUS[$(( (s + 1) % 4 ))]}" &
  [ -z "${SERIAL_REPS:-}" ] || wait
  train "len$len-main-r2" 0 "$len" "${GPUS[$(( (s + 2) % 4 ))]}" &
  train "len$len-pr-r2" 4 "$len" "${GPUS[$(( (s + 3) % 4 ))]}" &
  wait
  log_elapsed "len$len done"
}

[ -d "$HS" ] || hidden_states
i=0
lens=${LENS:-8192,16384,32768,65536}
for len in ${lens//,/ }; do
  wave "$len" $((i++))
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
