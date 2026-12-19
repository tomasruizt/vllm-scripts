#!/bin/bash
# KV cache size of main vs. the PR head, and a GPU sync check on the PR's sampling path.
# Usage: bash check_head.sh <main-sha> <pr-sha>
set -u
start=$(date +%s)
MAIN_SHA=$1
PR_SHA=$2
MODEL=RedHatAI/Qwen3-8B-FP8-dynamic
PORT=8123
VENV=~/code/vllm-topk-max/.venv
declare -A TREE=([main]=~/code/vllm-topk-main [top_k_max]=~/code/vllm-topk-max)
export CUDA_HOME=/usr/local/cuda-13.0 PATH=$VENV/bin:$PATH
mkdir -p logs

main() {
  setup_trees
  for variant in main top_k_max; do run_variant "$variant"; done
  grep -H "GPU KV cache size" logs/check_serve_*.log
  echo "elapsed_time=$(( $(date +%s) - start ))s"
}

setup_trees() {
  git -C ${TREE[main]} fetch -q origin && git -C ${TREE[main]} checkout -q "$MAIN_SHA"
  git -C ${TREE[top_k_max]} fetch -q origin && git -C ${TREE[top_k_max]} checkout -q "$PR_SHA"
  (cd ${TREE[top_k_max]} && VLLM_USE_PRECOMPILED=1 uv pip install -q -e .)
  (cd ${TREE[top_k_max]} && git ls-files --others --ignored --exclude-standard vllm \
    | grep -v __pycache__ | cpio -pdmu ${TREE[main]} 2>/dev/null)
}

# The PR server runs with VLLM_GPU_SYNC_CHECK=error and serves requests with mixed
# top-k (including one without top-k) to exercise both FlashInfer paths.
run_variant() {
  local variant=$1
  local sync_check=""
  [[ $variant == top_k_max ]] && sync_check=error
  VLLM_GPU_SYNC_CHECK=$sync_check PYTHONPATH=${TREE[$variant]} vllm serve $MODEL \
    --port $PORT --max-model-len 4096 --no-enable-prefix-caching \
    --disable-uvicorn-access-log > "logs/check_serve_${variant}.log" 2>&1 &
  local pid=$!
  timeout 900 bash -c "until curl -sf localhost:$PORT/health; do sleep 5; done" || return
  [[ $variant == top_k_max ]] && send_requests
  kill "$pid"; wait "$pid"
}

send_requests() {
  for k in 20 50 -1 20 5; do
    curl -s localhost:$PORT/v1/completions -H 'Content-Type: application/json' -d \
      "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":32,\"temperature\":0.6,\"top_p\":0.95,\"top_k\":$k}" \
      -o /dev/null -w "top_k=$k http=%{http_code}\n" &
  done
  wait
}

main
