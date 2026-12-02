#!/usr/bin/env bash
# Serve each VARIANT once on the GPUs that chg reserved, and run every (repeat, concurrency) cell.
# Usage, from the run directory: run.sh validate | run.sh VARIANT...
set -euo pipefail

ROOT=${ROOT:?set ROOT to the run directory}
VENV=${VENV:-$HOME/code/vllm-ple-av/.venv}
MODEL=${MODEL:-/mnt/nvme_stripe/playground/engine/hub_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13}
DRAFTER=${DRAFTER:-/mnt/nvme_stripe/playground/engine/hub_cache/models--incoai--Qwen3.8-Flash-Next-DFlash2/snapshots/a22a1744e85c17364dcc54a6a420af7135d4c7f6}
DATASET=${DATASET:-$ROOT/throughput_1k.jsonl}
CONCURRENCIES=${CONCURRENCIES:-1 4 16 64 128 256}
REPEATS=${REPEATS:-1}
MAX_NUM_SEQS=256
# Cells at which a variant is known to crash (DFlash2 OOM at c256 in the logits all-gather).
SKIP_CELLS=${SKIP_CELLS:-dflash2*:256}

cd "$ROOT"
source serve.sh

main() {
    if [[ $1 == validate ]]; then validate; return; fi
    trap 'stop_server; stop_monitors' EXIT
    trap 'exit 143' TERM INT
    local variant
    for variant in "$@"; do run_variant "$variant"; done
}

run_variant() {
    local variant=$1 spec port need cell
    spec=$(spec_config "$variant")
    need=$(capture_needed "$MAX_NUM_SEQS" "$spec")
    serve_env "$VENV" "$(tree_of "$variant")"
    port=$(free_port)
    start_monitors "$variant"
    serve_log START "$variant"
    if ! start_server "$variant" "$port" "${SERVER_ARGS[@]}" ${spec:+--speculative-config "$spec"} --max-cudagraph-capture-size "$need"; then
        serve_log START_FAILED "$variant"
    elif ! check_capture "$variant" "$need"; then
        serve_log CAPTURE_TOO_SMALL "$variant"
    else
        serve_log READY "$variant"
        for cell in $(cells "$REPEATS" "$CONCURRENCIES"); do
            server_alive || { serve_log SERVER_DEAD_SKIPPING_REST "$variant"; break; }
            run_variant_cell "$variant" "$cell" "$port"
        done
    fi
    stop_server
    stop_monitors
    serve_log DONE "$variant"
}

run_variant_cell() {
    local variant=$1 cell=$2 port=$3 concurrency=${2#*-c}
    if skipped "$variant" "$concurrency"; then serve_log SKIPPED "$variant $cell"; return; fi
    run_cell "$variant" "$cell" "$port" benchmark.yaml "$(duration "$concurrency")" DATASET="$DATASET" MODEL="$MODEL"
}

SERVER_ARGS=(--model "$MODEL" --served-model-name qwen38 --language-model-only
    --tensor-parallel-size 4 --enable-expert-parallel --moe-backend triton
    --max-num-seqs "$MAX_NUM_SEQS" --no-enable-prefix-caching --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}"
    --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --disable-uvicorn-access-log)

spec_config() {
    local sampling='"draft_sample_method":"probabilistic"'
    local av='"enable_adaptive_verification":true'
    local dflash="\"method\":\"dflash\",\"model\":\"$DRAFTER\""
    case $1 in
        nosd) ;;
        mtp4) echo "{\"method\":\"mtp\",\"num_speculative_tokens\":4,$sampling}" ;;
        mtp5) echo "{\"method\":\"mtp\",\"num_speculative_tokens\":5,$sampling}" ;;
        mtp5_av) echo "{\"method\":\"mtp\",\"num_speculative_tokens\":5,$sampling,$av}" ;;
        dflash2) echo "{$dflash,\"num_speculative_tokens\":7,$sampling}" ;;
        dflash2_av) echo "{$dflash,\"num_speculative_tokens\":7,$sampling,$av}" ;;
        dflash2_k4_pr | dflash2_k4_hcmean) echo "{$dflash,\"num_speculative_tokens\":4,$sampling}" ;;
        *) echo "unknown variant $1" >&2; return 1 ;;
    esac
}

# vLLM tree per variant. All trees share the venv's compiled extensions.
tree_of() {
    case $1 in
        *hcmean) echo "$HOME/code/vllm-pr66787-hcmean" ;;
        *k4_pr | mtp4 | nosd) echo "$HOME/code/vllm-pr66787" ;;
        *) echo "$HOME/code/vllm-ple-av" ;;
    esac
}

skipped() {
    local variant=$1 concurrency=$2 rule
    for rule in $SKIP_CELLS; do
        # shellcheck disable=SC2053  # the variant part of a rule is a glob
        [[ $variant == ${rule%%:*} && $concurrency == "${rule#*:}" ]] && return 0
    done
    return 1
}

# Ramp until c requests complete, plus a steady window of about 20 s.
duration() {
    case $1 in
        256) echo 90 ;;
        128) echo 60 ;;
        64) echo 45 ;;
        *) echo 30 ;;
    esac
}

validate() {
    local concurrency config
    mkdir -p validation
    for concurrency in $CONCURRENCIES; do
        config=validation/c$concurrency.yaml
        sed "s|__PORT__|8800|g; s|__ARTIFACTS__|$ROOT/validation/c$concurrency|g; s|__CONCURRENCIES__|$concurrency|g; s|__DURATIONS__|$(duration "$concurrency")|g; s|__DATASET__|$DATASET|g; s|__MODEL__|$MODEL|g" benchmark.yaml > "$config"
        "$AIPERF" config validate "$config" | tail -n1
    done
}

main "$@"
