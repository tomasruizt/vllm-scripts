# Shared setup of the runners: main and the PR tree share one venv, PYTHONPATH selects the tree.
# Deploy next to serve.sh and host_load.sh from benchmarking/ (see the Makefile).
source "$(dirname "${BASH_SOURCE[0]}")/serve.sh"
MODEL=RedHatAI/Qwen3-8B-FP8-dynamic
VENV=~/code/vllm-topk-max/.venv
declare -A TREE=([main]=~/code/vllm-topk-main [top_k_max]=~/code/vllm-topk-max)
SERVER_ARGS=(--model $MODEL --max-model-len 4096 --no-enable-prefix-caching --disable-uvicorn-access-log)
export CUDA_HOME=/usr/local/cuda-13.0
PORT=$(free_port)
mkdir -p results logs

# serve_variant <variant> <log_dir>: start the server on the variant's vLLM tree, fails if it dies.
serve_variant() {
  serve_env "$VENV" "${TREE[$1]}"
  start_server "$2" "$PORT" "${SERVER_ARGS[@]}"
}
