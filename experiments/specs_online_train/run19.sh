#!/bin/bash
# Run 19: validates the slot loader of speculators PR #1523 itself (branch code, no prototype monkeypatch), online:
# FP8 target on DP3 + 1 trainer GPU like runs 14 and 16. --loader-slots 0 (stock DataLoader) vs the default (4 slots),
# interleaved, with file transfer, then through Mooncake. Last, a 2-epoch run with gradient accumulation, so the
# trainer stops each epoch early and leaves batches in flight (the slot-leak path).
# Usage: run19.sh <out_dir> (4 GPUs: 3 vLLM + 1 trainer). Needs the branch at $ROOT/slots-branch.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8921
FP8=RedHatAI/Qwen3-8B-FP8-dynamic
BRANCH=$ROOT/slots-branch
HS_DIR=$HS_ROOT/run19
MC_MASTER=127.0.0.1:50081
MC_ARGS=(--hidden-states-backend mooncake --mooncake-master $MC_MASTER)
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
TRAIN_GPU=${GPUS[3]}
SERVE_GPUS="${GPUS[0]},${GPUS[1]},${GPUS[2]}"
echo "name,t_start,t_end" > "$D/runs.csv"
start_gpu_monitor "$D/gpu.csv"

serve() {  # serve <prov_dir> [launch extra]: the FP8 target on DP3 under the BF16 name
  local name=$MODEL  # read before the MODEL=$FP8 assignment below, which applies left to right
  CUDA_VISIBLE_DEVICES=$SERVE_GPUS MODEL=$FP8 LAUNCH_EXTRA="${2:-}" \
    VLLM_EXTRA="--data-parallel-size 3 --served-model-name $name" start_extract_server $PORT "$HS_DIR" "$1"
  wait_health $PORT 1200
  "$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$1/metrics.csv" &
  SCRAPER=$!
}

train() {  # train <name> <trainer args...>: the branch trainer on the last GPU
  local name=$1; shift
  mkdir -p "$D/$name"
  local t0; t0=$(date +%s.%N)
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$TRAIN_GPU PYTHONPATH="$BRANCH/src:$BRANCH/hs_connectors/src" \
    METRICS_JSONL="$D/$name/train_metrics.jsonl" "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" \
    --vllm-endpoint "http://localhost:$PORT/v1" --on-missing generate --train-data-ratio 0.99 \
    --save-path "$D/$name/ckpt" --log-dir "$D/$name/logs" --log-freq 1 "$@" > "$D/$name/train.log" 2>&1) \
    || log_elapsed "$name FAILED"
  echo "$name,$t0,$(date +%s.%N)" >> "$D/runs.csv"
  rm -rf "$D/$name/ckpt"
  log_elapsed "$name done"
}

drain() {  # requests the stopped trainer had prefetched still run in vLLM: wait them out, drop their files
  timeout 600 bash -c "until curl -s localhost:$PORT/metrics | awk '/^vllm:num_requests_(running|waiting)/ {s+=\$NF} END {exit s>0}'; do sleep 2; done" || true
  rm -rf "${HS_DIR:?}"/*
}

restart() { kill "$SCRAPER" 2>/dev/null || true; stop_server; }

file_run() {  # file_run <name> <trainer args...>
  train "$@" --data-path "$DATA" --hidden-states-path "$HS_DIR" --epochs 1 --max-steps 150
  drain
}

mooncake_run() {  # mooncake_run <name> <trainer args...>: fresh master and server, so no stale objects fill the store
  mkdir -p "$D/$1"
  setsid "$ROOT/vllm-venv/bin/mooncake_master" --rpc_port "${MC_MASTER#*:}" > "$D/$1/master.log" 2>&1 &
  local master=$!
  serve "$D/$1/vllm" "${MC_ARGS[*]} --mooncake-global-segment-gib 32"
  train "$@" --data-path "$DATA" "${MC_ARGS[@]}" --epochs 1 --max-steps 150
  restart
  kill -TERM -- "-$master" 2>/dev/null || true
}

serve "$D/vllm-file"
log_elapsed "server up"
file_run file-stock-r1 --loader-slots 0
file_run file-slots-r2
file_run file-stock-r3 --loader-slots 0
file_run file-slots-r4
train epochs-slots --data-path "$LOADER_DATA" --hidden-states-path "$HS_DIR" --epochs 2 --gradient-accumulation-steps 4
drain
restart
mooncake_run mc-stock-r1 --loader-slots 0
mooncake_run mc-slots-r2
mooncake_run mc-stock-r3 --loader-slots 0
mooncake_run mc-slots-r4
rm -rf "${HS_DIR:?}"
log_elapsed SWEEP_DONE
