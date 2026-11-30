#!/usr/bin/env bash
# One model, ABBA over K on one GPU: fresh server per cell, server metrics scraped around each AIPerf run.
# Usage: MODEL=qwen3-8b ROOT=~/benchmarks/dspark-fillin-k/<run> chg run --gpu-ids N -- bash run.sh
set -euo pipefail
root=${ROOT:?}
tree=${TREE:-$HOME/code/vllm-dspark-k}
py=$tree/.venv/bin/python
aiperf=$HOME/code/aiperf-venv/bin/aiperf
export HF_HOME=${HF_HOME:-/data/tomasruizt/huggingface}
export CUDA_HOME=/usr/local/cuda-13.0
# Own short TMPDIR: vLLM model locks in /tmp can belong to other users, and AIPerf IPC paths must stay under 107 chars.
export TMPDIR=/tmp/$USER-dspark-k
mkdir -p "$TMPDIR"
export PATH=$tree/.venv/bin:$CUDA_HOME/bin:$PATH
port=${PORT:?}
server_pid=""

case ${MODEL:?} in
  qwen3-8b) target=Qwen/Qwen3-8B; draft=mgoin/Qwen3-8B-speculator.dspark ;;
  nemotron) target=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4; draft=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark ;;
  mistral) target=mistralai/Mistral-Small-4-119B-2603; draft=RedHatAI/Mistral-Small-4-119B-2603-speculator.dspark ;;
  inkling-mini) target=thinkingmachines/Inkling-2-Mini; draft="" ;;  # draft ships in mtp.safetensors
esac
extra_args=()
[[ $MODEL == inkling-mini ]] && extra_args=(--reasoning-parser inkling)

# Mistral tokenizers reject chat_template_kwargs, and Mistral Small 4 does not reason by default.
chat_kwargs=(--extra-inputs '{"chat_template_kwargs":{"enable_thinking":false}}')
[[ $MODEL == mistral ]] && chat_kwargs=()

main() {
  mkdir -p "$root/$MODEL"
  trap stop_server EXIT
  nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit --format=csv > "$root/$MODEL/gpu-info.csv"
  for cell in ${CELLS:-base:7 base:8 base:8 base:7}; do run_cell "${cell%%:*}" "${cell##*:}"; done
  touch "$root/$MODEL/DONE"
}

run_cell() {
  local src=$1 k=$2 dir
  dir=$root/$MODEL/k$k-$src-$(date +%H%M%S)
  mkdir -p "$dir"
  local spec='{"method":"dspark"'
  [[ -n $draft ]] && spec+=',"model":"'"$draft"'"'
  [[ $k != auto ]] && spec+=',"num_speculative_tokens":'"$k"
  spec+='}'
  # The fix tree is a pure-Python overlay on the base install (compiled extensions symlinked).
  local pythonpath=""
  [[ $src == fix ]] && pythonpath=$FIX_TREE
  local cmd=(env PYTHONPATH="$pythonpath" vllm serve "$target" --max-model-len 8192 --max-num-seqs 64 --no-enable-prefix-caching
    --disable-uvicorn-access-log --gpu-memory-utilization 0.9 --port "$port" --speculative-config "$spec" "${extra_args[@]}")
  printf '%q ' "${cmd[@]}" > "$dir/server-command.txt"
  setsid "${cmd[@]}" > "$dir/server.log" 2>&1 &
  server_pid=$!
  timeout 1800 bash -c 'until curl -sf http://127.0.0.1:$1/health > /dev/null; do kill -0 $2 || exit 1; sleep 2; done' _ "$port" "$server_pid"
  warmup
  curl -s "http://127.0.0.1:$port/metrics" > "$dir/metrics-before.txt"
  local client=("$aiperf" profile --model "$target" --url "http://127.0.0.1:$port" --endpoint-type chat --streaming
    --input-file "$root/gsm8k.jsonl" --custom-dataset-type single_turn --request-count "${NREQ:-200}" --concurrency "${CONC:-16}"
    --extra-inputs max_tokens:512 --extra-inputs temperature:0
    "${chat_kwargs[@]}"
    --random-seed 0 --ui-type none --artifact-dir "$dir/aiperf")
  printf '%q ' "${client[@]}" > "$dir/client-command.txt"
  bash "$(dirname "$0")/host_load.sh" "$dir/host-load.txt" 5 &
  local load_pid=$!
  "${client[@]}" > "$dir/client.log" 2>&1
  kill "$load_pid"
  curl -s "http://127.0.0.1:$port/metrics" > "$dir/metrics-after.txt"
  stop_server
}

warmup() {
  local body='{"model":"'"$target"'","messages":[{"role":"user","content":"Count to 50."}],"max_tokens":128,"temperature":0}'
  for _ in 1 2 3 4; do curl -s "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > /dev/null; done
}

stop_server() {
  [[ -n $server_pid ]] || return 0
  kill -TERM -- "-$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}

main "$@"
