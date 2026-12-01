#!/bin/bash
# Starts `vllm serve` once per config, sends one request, stops the server and keeps the log.
# Runs on the GPU host. Usage: run_remote.sh <run_id> [config name ...]
set -uo pipefail

RUN_ID=$1
shift
ONLY=("$@")
VLLM_DIR=~/code/vllm-resolved-config-log
OUT=~/experiments/resolved_config_log/results/$RUN_ID
PORT=8433
COMMON=(--gpu-memory-utilization 0.6 --port $PORT --disable-uvicorn-access-log)
SMALL_MOE=inference-optimization/Qwen3-1.6B-A0.9B
DSV3_SMALL=inference-optimization/DeepSeek-V3-3.4B-A3.0B-small
LLAMA_SMALL=inference-optimization/Llama-3.2-0.5B-Instruct
BROKEN_DIR=$OUT/llama_small_broken_generation_config

main() {
    mkdir -p "$OUT"
    export CUDA_HOME=/usr/local/cuda-13.0 PATH=$VLLM_DIR/.venv/bin:$PATH
    git -C $VLLM_DIR log -1 --format='vllm_commit=%h' | tee "$OUT/run_info.txt"
    git -C $VLLM_DIR status --short | tee -a "$OUT/run_info.txt"
    make_model_dir_with_broken_generation_config

    run c01_fp8 1 generate Qwen/Qwen3-32B-FP8 --max-model-len 4096
    run c02_eagle3 1 generate Qwen/Qwen3-32B-FP8 --max-model-len 4096 \
        --speculative-config '{"model": "RedHatAI/Qwen3-32B-speculator.eagle3", "num_speculative_tokens": 3}'
    run c03_dspark 1 generate Qwen/Qwen3-4B --max-model-len 4096 \
        --speculative-config '{"model": "RedHatAI/Qwen3-4B-speculator.dspark"}'
    run c04_ngram 1 generate Qwen/Qwen3-0.6B --max-model-len 4096 \
        --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}'
    run c05_dsv3_tp2_ep 2 generate $DSV3_SMALL --max-model-len 4096 \
        --tensor-parallel-size 2 --enable-expert-parallel
    run c06_moe_dp2_ep 2 generate $SMALL_MOE --max-model-len 4096 \
        --data-parallel-size 2 --enable-expert-parallel
    run c07_dsv4 1 generate inference-optimization/DeepSeek-V4-Pro-3.7B-A3.4B-small --max-model-len 4096
    run c08_pooling 1 embed BAAI/bge-small-en-v1.5
    run c09_flags 1 generate Qwen/Qwen3-0.6B --max-model-len 4096 \
        --generation-config vllm --override-generation-config '{"temperature": 0.5}' \
        --kv-cache-dtype fp8 --enforce-eager \
        --hf-overrides '{"max_position_embeddings": 16384}' --api-key sk-SECRET-api-key-123
    run c10_broken_generation_config 1 generate "$BROKEN_DIR" --max-model-len 4096
    run c11_mm_qwen3vl 1 generate Qwen/Qwen3-VL-2B-Instruct --max-model-len 4096 \
        --limit-mm-per-prompt '{"image": 2, "video": 0}'
    run c12_lora 1 generate Qwen/Qwen3-0.6B --max-model-len 4096 \
        --enable-lora --max-lora-rank 16 --max-loras 2
    run c13_ct_w4a16 1 generate RedHatAI/Qwen3-8B-quantized.w4a16 --max-model-len 4096
    run c14_hybrid_granite 1 generate ibm-granite/granite-4.0-h-tiny --max-model-len 4096
    run c15_pp2 2 generate Qwen/Qwen3-0.6B --max-model-len 4096 --pipeline-parallel-size 2
    echo "elapsed_time=$SECONDS ALL_CONFIGS_DONE"
}

# A typo (double comma) makes the file invalid JSON. The temperature is a marker value.
make_model_dir_with_broken_generation_config() {
    [ -d "$BROKEN_DIR" ] && return
    hf download -q $LLAMA_SMALL --local-dir "$BROKEN_DIR" > /dev/null
    echo '{"temperature": 0.123,, "top_p": 0.9}' > "$BROKEN_DIR/generation_config.json"
}

run() {
    local name=$1 gpus=$2 kind=$3 model=$4
    shift 4
    if [ ${#ONLY[@]} -gt 0 ] && [[ ! " ${ONLY[*]} " == *" $name "* ]]; then return; fi
    local start=$SECONDS
    printf '%s\n' "vllm serve $model $* ${COMMON[*]}" > "$OUT/$name.cmd"
    chg run --gpus "$gpus" --timeout 30m --note "resolved-config-log $name" -- \
        bash "$0" --serve "$OUT/$name.log" "$kind" "$model" "$@" "${COMMON[@]}"
    echo "$name exit=$? elapsed_time=$((SECONDS - start))"
}

# Runs inside the GPU reservation.
serve() {
    local log=$1 kind=$2 model=$3
    shift 3
    vllm serve "$model" "$@" > "$log" 2>&1 &
    local pid=$!
    local headers=(-H 'Content-Type: application/json' -H 'Authorization: Bearer sk-SECRET-api-key-123')
    wait_until_ready $pid || { echo "server did not start"; return 1; }
    local served
    served=$(curl -s "${headers[@]}" localhost:$PORT/v1/models | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    if [ "$kind" = embed ]; then
        curl -s "${headers[@]}" localhost:$PORT/v1/embeddings \
            -d "{\"model\": \"$served\", \"input\": \"hello\"}" | cut -c1-120
    else
        curl -s "${headers[@]}" localhost:$PORT/v1/completions \
            -d "{\"model\": \"$served\", \"prompt\": \"The capital of France is\", \"max_tokens\": 8}" | cut -c1-200
    fi
    echo
    kill -INT $pid
    wait $pid
}

wait_until_ready() {
    local pid=$1
    timeout 1500 bash -c "until curl -sf localhost:$PORT/health > /dev/null; do sleep 3; kill -0 $pid 2>/dev/null || exit 1; done"
}

if [ "$RUN_ID" = --serve ]; then
    export CUDA_HOME=/usr/local/cuda-13.0 PATH=$VLLM_DIR/.venv/bin:$PATH
    serve "$@"
else
    main
fi
