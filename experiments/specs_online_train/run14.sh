#!/bin/bash
# Run 14: online end-to-end, enough producers. FP8 target served on DP3 (~170K tok/s) + 1 trainer GPU, stock
# DataLoader vs slots loader (stock/slots/stock/slots). Then a guardrail on 1 vLLM GPU (producer-bound): stock, slots.
# The FP8 server is served under the BF16 name, so the trainer (BF16 verifier config and lm_head) accepts it.
# Usage: run14.sh <out_dir> (DP+1 GPUs: DP vLLM + 1 trainer). Env: DP (default 3), GUARD=0 skips the DP1 guardrail.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8901
FP8=RedHatAI/Qwen3-8B-FP8-dynamic
HS_DIR=$HS_ROOT/run14
DP=${DP:-3}
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
TRAIN_GPU=${GPUS[$DP]}
SERVE_GPUS=$(IFS=,; echo "${GPUS[*]:0:$DP}")
echo "name,t_start,t_end" > "$D/runs.csv"
start_gpu_monitor "$D/gpu.csv"

serve() {  # serve <gpus> <dp size>, the FP8 target under the BF16 name
  local name=$MODEL
  CUDA_VISIBLE_DEVICES=$1 MODEL=$FP8 VLLM_EXTRA="--data-parallel-size $2 --served-model-name $name" \
    start_extract_server $PORT "$HS_DIR" "$D/vllm-dp$2"
  wait_health $PORT 1200
  "$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$D/vllm-dp$2/metrics.csv" &
  SCRAPER=$!
  log_elapsed "FP8 server up, DP$2 on GPUs $1"
}

train() {  # train <name> <slot_loader 0|1> <max_steps>
  mkdir -p "$D/$1"
  local t0; t0=$(date +%s.%N)
  (cd "$SPEC_DIR" && CUDA_VISIBLE_DEVICES=$TRAIN_GPU SLOT_LOADER=$2 METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --data-path "$DATA" \
    --vllm-endpoint "http://localhost:$PORT/v1" --on-missing generate --hidden-states-path "$HS_DIR" \
    --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 --max-steps "$3" \
    --log-freq 1 > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  echo "$1,$t0,$(date +%s.%N)" >> "$D/runs.csv"
  rm -rf "$D/$1/ckpt"
  drain
  log_elapsed "$1 done"
}

drain() {  # requests the stopped trainer had prefetched still run in vLLM: wait them out, drop their files
  timeout 600 bash -c "until curl -s localhost:$PORT/metrics | awk '/^vllm:num_requests_(running|waiting)/ {s+=\$NF} END {exit s>0}'; do sleep 2; done" || true
  rm -rf "${HS_DIR:?}"/*
}

restart() { kill "$SCRAPER" 2>/dev/null || true; stop_server; }

serve "$SERVE_GPUS" "$DP"
train "dp$DP-stock-r1" 0 150
train "dp$DP-slots-r2" 1 150
train "dp$DP-stock-r3" 0 150
train "dp$DP-slots-r4" 1 150
restart
if [ "${GUARD:-1}" = 1 ]; then
  serve "${GPUS[0]}" 1
  train dp1-stock-r5 0 80
  train dp1-slots-r6 1 80
  restart
fi
rm -rf "${HS_DIR:?}"
log_elapsed DONE
