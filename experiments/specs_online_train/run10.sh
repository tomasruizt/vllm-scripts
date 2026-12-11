#!/bin/bash
# Run 10: nsys profile of plain prefill, 1 GPU vs DP2 on the same 2 GPUs, 5 s window under c64 load.
# Usage: run10.sh <out_dir> (2 GPUs from chg)
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8871
G0=${CUDA_VISIBLE_DEVICES%%,*}
ALL=$CUDA_VISIBLE_DEVICES
NSYS=(nsys profile --trace=cuda,nvtx --trace-fork-before-exec=true --cuda-graph-trace=node --sample=none
  --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true)

profile() {  # profile <name> <gpus> <extra vllm args...>
  local name=$1 gpus=$2; shift 2
  mkdir -p "$D/$name"
  CUDA_VISIBLE_DEVICES=$gpus start_group "$D/$name/vllm.log" "${NSYS[@]}" -o "$D/$name/trace" \
    "$ROOT/vllm-venv/bin/vllm" serve "$MODEL" --port $PORT "${VLLM_COMMON[@]}" --enable-scale-out \
    --renderer-num-workers 2 --profiler-config '{"profiler": "cuda"}' "$@"
  wait_health $PORT 1200
  "$ROOT/vllm-venv/bin/vllm" bench serve --backend vllm --base-url "http://localhost:$PORT" --endpoint /v1/completions \
    --model "$MODEL" --dataset-name custom --dataset-path "$PROMPTS" --custom-output-len 1 --skip-chat-template \
    --ignore-eos --num-prompts 2000 --max-concurrency 64 > "$D/$name/bench.log" 2>&1 &
  local bench=$!
  sleep 30
  curl -s "localhost:$PORT/metrics" | grep -E '^vllm:prompt_tokens_total' > "$D/$name/metrics_start.txt"
  curl -s -X POST "localhost:$PORT/start_profile"
  sleep 5
  curl -s -X POST "localhost:$PORT/stop_profile"
  curl -s "localhost:$PORT/metrics" | grep -E '^vllm:prompt_tokens_total' > "$D/$name/metrics_stop.txt"
  kill "$bench" 2>/dev/null || true
  stop_server
  log_elapsed "$name profiled"
}

profile single "$G0"
profile dp2 "$ALL" --data-parallel-size 2
for n in single dp2; do nsys export --type sqlite --force-overwrite true -o "$D/$n/trace.sqlite" "$D/$n/trace.nsys-rep" > /dev/null; done
log_elapsed DONE
