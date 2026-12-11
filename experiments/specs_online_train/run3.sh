#!/bin/bash
# Run 3: end-to-end online training, 1 vLLM extraction GPU + 1 trainer GPU, hidden states via files on /dev/shm.
# Usage: run3.sh <out_dir> (2 GPUs from chg: the first serves vLLM, the second trains).
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8812
MAX_STEPS=${MAX_STEPS:-60}
HS_DIR=$HS_ROOT/run3
VLLM_GPU=${CUDA_VISIBLE_DEVICES%%,*}
TRAIN_GPU=${CUDA_VISIBLE_DEVICES##*,}
start_gpu_monitor "$D/gpu.csv"

mkdir -p "$D/vllm"
CUDA_VISIBLE_DEVICES=$VLLM_GPU start_extract_server $PORT "$HS_DIR" "$D/vllm"
wait_health $PORT 1200
log_elapsed "extraction server up on GPU $VLLM_GPU"
"$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$D/vllm/metrics.csv" &
SCRAPER=$!

cd "$SPEC_DIR"
CUDA_VISIBLE_DEVICES=$TRAIN_GPU METRICS_JSONL="$D/train_metrics.jsonl" "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" \
  "${TRAIN_RECIPE[@]}" --data-path "$DATA" --vllm-endpoint "http://localhost:$PORT/v1" --on-missing generate \
  --hidden-states-path "$HS_DIR" --save-path "$D/ckpt" --log-dir "$D/logs" --epochs 1 --max-steps "$MAX_STEPS" \
  --log-freq 1 > "$D/train.log" 2>&1
log_elapsed "trainer done on GPU $TRAIN_GPU"

cleanup
rm -rf "${HS_DIR:?}" "$D/ckpt"
log_elapsed DONE
