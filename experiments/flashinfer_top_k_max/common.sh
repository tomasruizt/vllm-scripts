# Shared setup of the runners: main and the PR commit run from trees that share the venv of BUILT_TREE
# (a PR checkout installed with VLLM_USE_PRECOMPILED=1), PYTHONPATH selects the tree.
# Source it with the main and PR commits: source common.sh <main-sha> <pr-sha>
source "$(dirname "${BASH_SOURCE[0]}")/benchmarking/serve.sh"
MODEL=RedHatAI/Qwen3-8B-FP8-dynamic
BUILT_TREE=${BUILT_TREE:-$HOME/code/vllm-topk-max}
VENV=$BUILT_TREE/.venv
SERVER_ARGS=(--model $MODEL --max-model-len 4096 --no-enable-prefix-caching --disable-uvicorn-access-log)
export CUDA_HOME=/usr/local/cuda-13.0
declare -A TREE
TREE[main]=$(prepare_tree "$BUILT_TREE" "${1:?main sha}") || exit 1
TREE[top_k_max]=$(prepare_tree "$BUILT_TREE" "${2:?pr sha}") || exit 1
PORT=$(free_port)
mkdir -p results logs

# serve_variant <variant> <log_dir>: start the server on the variant's vLLM tree, fails if it dies.
serve_variant() {
  serve_env "$VENV" "${TREE[$1]}"
  start_server "$2" "$PORT" "${SERVER_ARGS[@]}"
}
