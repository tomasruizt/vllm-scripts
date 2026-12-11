#!/bin/bash
# Run 16: like run 14 (FP8 target on DP3 + 1 trainer GPU, stock vs slots, interleaved), but hidden states go
# through a local Mooncake store (TCP) instead of files. Master and server restart per run, so objects the stopped
# trainer prefetched don't fill the store. Usage: run16.sh <out_dir> (4 GPUs from chg: 3 vLLM + 1 trainer)
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8911
FP8=RedHatAI/Qwen3-8B-FP8-dynamic
MC_MASTER=127.0.0.1:50061
MC_ARGS=(--hidden-states-backend mooncake --mooncake-master $MC_MASTER)
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
TRAIN_GPU=${GPUS[3]}
echo "name,t_start,t_end" > "$D/runs.csv"
start_gpu_monitor "$D/gpu.csv"

run() {  # run <name> <slot_loader 0|1> <max_steps>: fresh master + DP3 server, train, stop both
  mkdir -p "$D/$1"
  setsid "$ROOT/vllm-venv/bin/mooncake_master" --rpc_port "${MC_MASTER#*:}" > "$D/$1/master.log" 2>&1 &
  MASTER=$!
  local name=$MODEL
  CUDA_VISIBLE_DEVICES="${GPUS[0]},${GPUS[1]},${GPUS[2]}" MODEL=$FP8 \
    LAUNCH_EXTRA="${MC_ARGS[*]} --mooncake-global-segment-gib 32" \
    VLLM_EXTRA="--data-parallel-size 3 --served-model-name $name" \
    start_extract_server $PORT "$HS_ROOT/run16" "$D/$1/vllm"
  wait_health $PORT 1200
  "$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$D/$1/vllm/metrics.csv" &
  local scraper=$!
  local t0; t0=$(date +%s.%N)
  (cd "$SPEC_DIR" && CUDA_VISIBLE_DEVICES=$TRAIN_GPU SLOT_LOADER=$2 METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --data-path "$DATA" "${MC_ARGS[@]}" \
    --vllm-endpoint "http://localhost:$PORT/v1" --on-missing generate \
    --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 --max-steps "$3" \
    --log-freq 1 > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  echo "$1,$t0,$(date +%s.%N)" >> "$D/runs.csv"
  rm -rf "$D/$1/ckpt"
  kill "$scraper" 2>/dev/null || true
  stop_server
  kill -TERM -- "-$MASTER" 2>/dev/null || true
  log_elapsed "$1 done"
}

if [ "${SMOKE:-0}" = 1 ]; then  # connector check: one short stock run
  run mc-smoke 0 20
else
  run mc-stock-r1 0 150
  run mc-slots-r2 1 150
  run mc-stock-r3 0 150
  run mc-slots-r4 1 150
fi
rm -rf "${HS_ROOT:?}/run16"
log_elapsed SWEEP_DONE
