#!/bin/bash
# Run 1: vLLM producer alone on 1 GPU. Prefill throughput with hidden-state extraction (file connector on /dev/shm)
# vs plain prefill, swept over request concurrency. Usage: run1.sh <out_dir> (GPU from chg).
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=${PORT:-8811}
CONCURRENCIES=(${CONCURRENCIES:-1 4 16 64 256})
MODES=${MODES:-hs plain}
HS_DIR=$HS_ROOT/run1-$PORT
OUT=$HS_ROOT/run1_out-$PORT
echo "mode,c,n,t_start,t_end" > "$D/points.csv"
start_gpu_monitor "$D/gpu.csv"

num_samples() { if (( $1 < 16 )); then echo 500; else echo 1000; fi; }

hs_point() {  # hs_point <c> <n>
  rm -rf "${OUT:?}"
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA" \
    --endpoint "http://localhost:$PORT/v1" --output "$OUT" --max-samples "$2" --concurrency "$1" \
    > "$D/hs/gen_c$1.log" 2>&1
  rm -rf "${OUT:?}"
}

plain_point() {  # plain_point <c> <n>
  "$ROOT/vllm-venv/bin/vllm" bench serve --backend vllm --base-url "http://localhost:$PORT" --endpoint /v1/completions \
    --model "$MODEL" --dataset-name custom --dataset-path "$PROMPTS" --custom-output-len 1 --skip-chat-template \
    --ignore-eos --num-prompts "$2" --max-concurrency "$1" --save-result --result-dir "$D/plain" \
    --result-filename "c$1.json" > "$D/plain/bench_c$1.log" 2>&1
}

sweep() {  # sweep <mode>: warm up, then one measured point per concurrency
  "$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$D/$1/metrics.csv" &
  SCRAPER=$!
  "${1}_point" 8 32
  mkdir -p "$D/$1/warmup" && mv "$D/$1/"*c8[._]* "$D/$1/warmup/"
  for c in "${CONCURRENCIES[@]}"; do
    local n; n=$(num_samples "$c")
    local t0; t0=$(date +%s.%N)
    "${1}_point" "$c" "$n"
    echo "$1,$c,$n,$t0,$(date +%s.%N)" >> "$D/points.csv"
    log_elapsed "$1 c=$c n=$n done"
  done
  kill "$SCRAPER"
}

run_hs() {
  start_extract_server $PORT "$HS_DIR" "$D/hs"
  wait_health $PORT 1200
  log_elapsed "extraction server up"
  sweep hs
  stop_server
  rm -rf "${HS_DIR:?}"
}

run_plain() {
  start_group "$D/plain/vllm.log" "$ROOT/vllm-venv/bin/vllm" serve "$MODEL" --port $PORT "${VLLM_COMMON[@]}" \
    --enable-scale-out --renderer-num-workers 2 ${VLLM_EXTRA:-}
  wait_health $PORT 1200
  log_elapsed "plain server up"
  sweep plain
  stop_server
}

mkdir -p "$D/hs" "$D/plain"
for mode in $MODES; do "run_$mode"; done
log_elapsed DONE
