#!/bin/bash
# GSM8K with top-k/top-p sampling, main vs. the top_k_max change (3 runs each).
# No per-request seed: a seed makes vLLM skip the FlashInfer sampler.
set -u
start=$(date +%s)
MODEL=RedHatAI/Qwen3-8B-FP8-dynamic
PORT=8123
VENV=~/code/vllm-topk-max/.venv
declare -A TREE=([main]=~/code/vllm-topk-main [top_k_max]=~/code/vllm-topk-max)
export CUDA_HOME=/usr/local/cuda-13.0 PATH=$VENV/bin:$PATH
mkdir -p logs

main() {
  check_fast_path
  for variant in main top_k_max; do run_variant "$variant"; done
  echo "elapsed_time=$(( $(date +%s) - start ))s"
}

# The new distribution test must take FlashInfer's top-k-first path.
check_fast_path() {
  python -c "
import torch, flashinfer.sampling as s
x = torch.randn(2000, 64 * 1024, device='cuda')
k = torch.tensor([5, 50], device='cuda').repeat(1000)
print('fast path used by test:', s._top_k_first_fast_path_applicable(x, k, None, 50))"
}

run_variant() {
  local variant=$1
  PYTHONPATH=${TREE[$variant]} vllm serve $MODEL --port $PORT \
    --max-model-len 4096 --no-enable-prefix-caching --disable-uvicorn-access-log \
    > "logs/acc_serve_${variant}.log" 2>&1 &
  local pid=$!
  timeout 900 bash -c "until curl -sf localhost:$PORT/health; do sleep 5; done" || return
  for rep in 0 1 2; do gsm8k "$variant" "$rep"; done
  kill "$pid"; wait "$pid"
}

gsm8k() {
  (cd ~/code/vllm-topk-max && python -c "
from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k
r = evaluate_gsm8k(num_questions=1319, num_shots=5, max_tokens=256,
    host='http://127.0.0.1', port=$PORT, temperature=0.6, seed=None,
    top_p=0.95, top_k=20)
print('GSM8K $1 rep=$2', {k: r[k] for k in ('accuracy', 'invalid_rate', 'latency')})")
}

main
