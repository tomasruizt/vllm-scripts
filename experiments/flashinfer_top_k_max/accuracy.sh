#!/bin/bash
# GSM8K with top-k/top-p sampling, main vs. the top_k_max change (3 runs each).
# No per-request seed: a seed makes vLLM skip the FlashInfer sampler.
# Usage: bash accuracy.sh <main-sha> <pr-sha>
set -u
source "$(dirname "$0")/common.sh" "$@"

main() {
  for variant in main top_k_max; do run_variant "$variant"; done
  echo "elapsed_time=${SECONDS}s"
}

run_variant() {
  local variant=$1
  serve_variant "$variant" "logs/acc_serve_${variant}" || return
  for rep in 0 1 2; do gsm8k "$variant" "$rep"; done
  stop_server
}

gsm8k() {
  (cd ${TREE[top_k_max]} && "$PYTHON" -c "
from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k
r = evaluate_gsm8k(num_questions=1319, num_shots=5, max_tokens=256,
    host='http://127.0.0.1', port=$PORT, temperature=0.6, seed=None,
    top_p=0.95, top_k=20)
print('GSM8K $1 rep=$2', {k: r[k] for k in ('accuracy', 'invalid_rate', 'latency')})")
}

main
