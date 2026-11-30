#!/usr/bin/env bash
# One GPU, one server per arm in the given order (one arm per repeat), each sweeping CONCURRENCIES.
# Arms: cap1g (AV, production 1GiB rejection-sampler chunk cap), cap8g (AV, cap lifted), avoff (fixed K).
# Usage: run.sh GPU_ID "ARM ARM ARM"   (from the run directory, inside a chg reservation)
set -euo pipefail
GPU_ID=$1 ARMS=$2
MODEL=${MODEL:-Qwen/Qwen3-4B}
SPEC_MODEL=${SPEC_MODEL:-RedHatAI/Qwen3-4B-speculator.dflash2}
K=${K:-8}
TP=${TP:-1}
CONCURRENCIES=${CONCURRENCIES:-128 256 512}
WAVES=${WAVES:-128:14 256:9 512:6}  # requests = c * waves, ~30s steady window each (see README)
PORT=$((8700 + ${GPU_ID%%,*}))
ROOT=$PWD
VENV=$HOME/code/vllm-av-headroom/.venv
export HF_HOME=/data/tomasruizt/huggingface HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda-13.0
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
unset AV_TRACE_PATH AV_TRACE_VERIFY_ALL
SERVER_PID="" LOAD_PID=""

main() {
  trap cleanup EXIT
  trap 'exit 143' TERM INT
  bash host_load.sh "host-load-gpu$GPU_ID.txt" &
  LOAD_PID=$!
  local repeat=1 arm
  for arm in $ARMS; do run_session "r$repeat-$arm" "$arm"; repeat=$((repeat + 1)); done
}

run_session() {  # <dir> <arm>
  local dir=$1 arm=$2 c
  mkdir -p "$dir"
  echo "$GPU_ID $(nvidia-smi --query-gpu=name,uuid --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")" > "$dir/gpu.txt"
  git -C "$HOME/code/vllm-av-headroom" log -1 --format='%H %cs %s' > "$dir/commit.txt"
  local serve; serve=$(serve_args "$arm")
  export AV_TRACE_MAX_CHUNK_BYTES; AV_TRACE_MAX_CHUNK_BYTES=$(chunk_bytes "$arm")
  echo "AV_TRACE_MAX_CHUNK_BYTES=$AV_TRACE_MAX_CHUNK_BYTES $serve" > "$dir/serve-command.txt"
  ! curl -s "http://127.0.0.1:$PORT/health" >/dev/null || { echo "port $PORT busy" >&2; exit 1; }
  eval "local args=($serve)"
  "${args[@]}" > "$dir/server.log" 2>&1 &  # direct child, so SERVER_PID is the server itself
  SERVER_PID=$!
  timeout 1800 bash -c "until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do kill -0 $SERVER_PID || exit 1; sleep 5; done"
  for c in $CONCURRENCIES; do run_cell "$dir" "$c"; done
  stop_server
}

stop_server() {
  kill "$SERVER_PID" || true
  wait "$SERVER_PID" || true
  SERVER_PID=""
}

chunk_bytes() { [[ $1 == cap8g ]] && echo $((8 << 30)) || echo $((1 << 30)); }

serve_args() {  # <arm>
  local av=true max_seqs; max_seqs=$(tr ' ' '\n' <<< "$CONCURRENCIES" | sort -n | tail -1)
  [[ $1 != avoff ]] || av=false
  local spec="{\"model\":\"$SPEC_MODEL\",\"num_speculative_tokens\":$K,\"method\":\"dflash\",\"enable_adaptive_verification\":$av}"
  local args=(vllm serve "$MODEL" --port "$PORT" --max-model-len 16384 --max-num-seqs "$max_seqs" --tensor-parallel-size "$TP"
    --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 --no-enable-prefix-caching
    --disable-uvicorn-access-log --speculative-config "$spec"
    --default-chat-template-kwargs '{"enable_thinking": true}'
    --compilation-config "{\"max_cudagraph_capture_size\": $((max_seqs * (K + 1)))}")
  printf '%q ' "${args[@]}"
}

run_cell() {  # <dir> <concurrency>
  local dir=$1 c=$2 waves; waves=$(tr ' ' '\n' <<< "$WAVES" | sed -n "s/^$c://p")
  echo "CELL $dir c$c $(date -u +%FT%TZ)"
  timeout 900 "$HOME/.venv/bin/aiperf" profile --model "$MODEL" --tokenizer "$MODEL" --url "http://127.0.0.1:$PORT" \
    --endpoint-type chat --streaming --input-file "$ROOT/prompts/mixed.jsonl" \
    --custom-dataset-type single_turn --dataset-sampling-strategy sequential \
    --concurrency "$c" --request-count $((c * waves)) --warmup-request-count "$c" \
    --extra-inputs max_tokens:1024 --extra-inputs temperature:0 \
    --artifact-dir "$dir/aiperf/c$c" --ui-type none > "$dir/aiperf-c$c.log" 2>&1 \
    || echo "aiperf $dir c$c exit $?" >> failures.txt
}

cleanup() {
  local code=$?
  [[ -z $SERVER_PID ]] || stop_server
  [[ -z $LOAD_PID ]] || kill "$LOAD_PID" || true
  echo "$code" > "exit-code-gpu$GPU_ID.txt"
}

main
