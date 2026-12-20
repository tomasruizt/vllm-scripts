#!/usr/bin/env bash
# A/B serving benchmark. Each arm is a vLLM commit, served with the venv of one built tree (prepare_tree).
# Sessions alternate the arms in ABBA order, each starts one server and runs every concurrency as an AIPerf
# cell. `make launch` runs it in the run directory under chg, see the Makefile.
# Usage: run.sh ARM=COMMIT..., e.g. run.sh main=f943c94721 pr=04bb436e36
set -euo pipefail
source benchmarking/serve.sh

BUILT_TREE=${BUILT_TREE:-$HOME/code/vllm-cg-main}  # its .venv serves every arm
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
DATASET=${DATASET:-$HOME/runs/hopper-decode-cg-20261207/throughput_1k.jsonl}
CONCURRENCIES=${CONCURRENCIES:-1 16 64}
REPEATS=${REPEATS:-1 2}
DURATION=${DURATION:-40}  # seconds per cell: the ramp to c completions plus a steady window of ~30 s
MAX_NUM_SEQS=256
SERVER_ARGS=(--model "$MODEL" --max-num-seqs "$MAX_NUM_SEQS" --max-cudagraph-capture-size "$MAX_NUM_SEQS"
    --no-enable-prefix-caching --disable-uvicorn-access-log)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
declare -A TREES
FAILED_SESSIONS=0

main() {
    trap 'stop_server; stop_monitors' EXIT
    trap 'exit 143' TERM INT
    local arm session
    (( $# )) || { echo "usage: run.sh ARM=COMMIT..." >&2; return 2; }
    for arm in "$@"; do prepare_arm "${arm%%=*}" "${arm#*=}"; done
    start_monitors .
    for session in $(sessions "$REPEATS" "${@%%=*}"); do run_session "$session"; done
    stop_monitors
    echo "failed_sessions=$FAILED_SESSIONS failed_cells=$CELL_FAILURES elapsed_time=${SECONDS}s"
    (( FAILED_SESSIONS + CELL_FAILURES == 0 ))
}

# Different flags per arm, e.g. for an A/B of one commit with a feature off and on.
arm_args() {
    case $1 in
        *) ;;
    esac
}

prepare_arm() {
    local arm=$1 commit=$2
    TREES[$arm]=$(prepare_tree "$BUILT_TREE" "$commit")
    echo "$arm $(git -C "${TREES[$arm]}" rev-parse HEAD) ${TREES[$arm]}" >> arms.txt
}

run_session() {
    local session=$1 arm=${1#*-} repeat=${1%%-*} port cell
    serve_env "$BUILT_TREE/.venv" "${TREES[$arm]}"
    port=$(free_port)
    serve_log START "$session"
    # shellcheck disable=SC2046  # arm_args prints separate flags
    if ! start_server "$session" "$port" "${SERVER_ARGS[@]}" $(arm_args "$arm"); then
        fail_session START_FAILED "$session"
        return
    fi
    if ! check_capture "$session" "$MAX_NUM_SEQS"; then
        fail_session CAPTURE_TOO_SMALL "$session"
        return
    fi
    for cell in $(cells "${repeat#r}" "$CONCURRENCIES"); do
        server_alive || { fail_session SERVER_DIED_SKIPPING_REST "$session"; return; }
        run_cell "$session" "$cell" "$port" benchmark.yaml "$DURATION" MODEL="$MODEL" DATASET="$DATASET"
    done
    stop_server
}

fail_session() {
    serve_log "$1" "$2"
    FAILED_SESSIONS=$((FAILED_SESSIONS + 1))
    stop_server
}

main "$@"
