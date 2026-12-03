#!/usr/bin/env bash
# One lane: serve each VARIANT once on the GPU in CUDA_VISIBLE_DEVICES and run every concurrency cell.
# Usage, from the run directory: run.sh VARIANT...   (launch.sh rotates the variant order per lane)
set -euo pipefail

ROOT=${ROOT:?set ROOT to the run directory}
VENVS=${VENVS:?set VENVS to the directory with the vllm and sglang venvs}
CONCURRENCIES=${CONCURRENCIES:-1 4 16 32 64 128}
REPEATS=${REPEATS:-1}
MAX_NUM_SEQS=128
# SGLang reserves sliding-window KV for every running request up front, so on H100 only 24 fit (BF16 KV) with
# SGLANG_SWA_EVICTION_INTERVAL=32, SGLANG_MAX_PREFILL=8192 and SGLANG_MEM_FRACTION=0.9.
SGLANG_MAX_RUNNING=${SGLANG_MAX_RUNNING:-$MAX_NUM_SEQS}
# On B200 set VLLM_BLOCK_SIZE=32. By default vLLM gives the head-512 global layers 128-token pages, which have no
# TRT-LLM context kernel, so the server crashes. 64-token pages keep TRT-LLM attention with full CUDA graphs.
VLLM_BLOCK_SIZE=${VLLM_BLOCK_SIZE:-}
MAX_MODEL_LEN=8192
MODEL=RedHatAI/gemma-4-31B-it-FP8-block
MTP_DRAFTER=google/gemma-4-31B-it-assistant
DFLASH_DRAFTER=RedHatAI/gemma-4-31B-it-speculator.dflash
export AIPERF=$VENVS/aiperf/bin/aiperf
HERE=$(cd "$(dirname "$0")" && pwd)  # the run directory with the scripts and the dataset, ROOT is the lane

cd "$ROOT"
source "$HERE/serve.sh"

main() {
    trap 'stop_server; stop_monitors' EXIT
    trap 'exit 143' TERM INT
    local variant
    for variant in "$@"; do run_variant "$variant"; done
    serve_log LANE_DONE "$*"
}

run_variant() {
    local variant=$1 port dir=$1
    port=$(free_port)
    start_monitors "$dir"
    serve_log START "$variant"
    if ! start_variant "$variant" "$port"; then
        serve_log START_FAILED "$variant"
    else
        serve_log READY "$variant elapsed_time=${SECONDS}s"
        # SGLang JIT-compiles kernels on its first requests (58 s TTFT seen at c1), so warm up before measuring.
        run_cell "$dir" w1-c8 "$port" "$HERE/benchmark.yaml" 40 DATASET="$HERE/throughput_1k.jsonl" MODEL="$MODEL"
        for cell in $(cells "$REPEATS" "$CONCURRENCIES"); do
            run_cell "$dir" "$cell" "$port" "$HERE/benchmark.yaml" "$(duration "${cell#*-c}")" DATASET="$HERE/throughput_1k.jsonl" MODEL="$MODEL"
        done
    fi
    stop_server
    stop_monitors
    serve_log DONE "$variant elapsed_time=${SECONDS}s"
}

start_variant() {
    local variant=$1 port=$2
    case $variant in
        vllm_*) start_vllm "$variant" "$port" "$(vllm_spec "$variant")" ;;
        sglang_*) start_sglang "$variant" "$port" $(sglang_spec "$variant") ;;
    esac
}

start_vllm() {
    local variant=$1 port=$2 spec=$3 need
    need=$(capture_needed "$MAX_NUM_SEQS" "$spec")
    # AV prices verify tokens from dummy steps at 8192 tokens of context by default, far above this workload's ~1.4k.
    [[ $variant == *_ctx* ]] && local -x VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=${variant##*_ctx}
    serve_env "$VENVS/vllm"
    SERVER_MODULE=vllm.entrypoints.openai.api_server start_server "$variant" "$port" --model "$MODEL" \
        --served-model-name gemma --language-model-only --max-num-seqs "$MAX_NUM_SEQS" --max-model-len "$MAX_MODEL_LEN" \
        --no-enable-prefix-caching --disable-uvicorn-access-log --max-cudagraph-capture-size "$need" \
        ${spec:+--speculative-config "$spec"} ${VLLM_BLOCK_SIZE:+--block-size "$VLLM_BLOCK_SIZE"} || return 1
    check_capture "$variant" "$need"
}

start_sglang() {
    local variant=$1 port=$2
    shift 2
    serve_env "$VENVS/sglang"
    SERVER_MODULE=sglang.launch_server start_server "$variant" "$port" --model-path "$MODEL" --served-model-name gemma \
        --max-running-requests "$SGLANG_MAX_RUNNING" --cuda-graph-max-bs-decode "$SGLANG_MAX_RUNNING" ${SGLANG_MEM_FRACTION:+--mem-fraction-static "$SGLANG_MEM_FRACTION"} ${SGLANG_MAX_PREFILL:+--max-prefill-tokens "$SGLANG_MAX_PREFILL"} --context-length "$MAX_MODEL_LEN" \
        --disable-radix-cache --enable-metrics ${SGLANG_ATTN:+--attention-backend "$SGLANG_ATTN"} "$@"
}

vllm_spec() {
    case $1 in
        vllm_nosd) ;;
        vllm_mtp5) echo "{\"method\":\"mtp\",\"model\":\"$MTP_DRAFTER\",\"num_speculative_tokens\":5}" ;;
        vllm_dflash7) echo "{\"method\":\"dflash\",\"model\":\"$DFLASH_DRAFTER\",\"num_speculative_tokens\":7}" ;;
        vllm_mtp5_av) vllm_spec vllm_mtp5 | sed 's/}$/,"enable_adaptive_verification":true}/' ;;
        vllm_dflash7_av) vllm_spec vllm_dflash7 | sed 's/}$/,"enable_adaptive_verification":true}/' ;;
        *_av_ctx*) vllm_spec "${1%_ctx*}" ;;  # AV with a cost table profiled at that context length
        *) echo "unknown variant $1" >&2; return 1 ;;
    esac
}

# Flags of the SGLang Gemma 4 cookbook (NEXTN with the assistant drafter).
sglang_spec() {
    case $1 in
        sglang_nosd) ;;
        sglang_mtp5) echo "--speculative-algorithm NEXTN --speculative-draft-model-path $MTP_DRAFTER --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1" ;;
        *) echo "unknown variant $1" >&2; return 1 ;;
    esac
}

# Long enough for the c-th completion (about 1k output tokens per request) plus a ~30 s steady window. Low
# concurrency runs longer so that it completes enough requests (~30 at c1) to cover all prompt categories.
duration() {
    case $1 in
        128 | 1) echo 120 ;;
        64 | 4) echo 90 ;;
        *) echo "${DURATION:-60}" ;;
    esac
}

main "$@"
