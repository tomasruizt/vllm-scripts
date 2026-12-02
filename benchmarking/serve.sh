# Shared vLLM server lifecycle and AIPerf cells for experiment runners. Source it from a run.sh:
#   source serve.sh
#   serve_env "$VENV" "$SOURCE_TREE"
#   port=$(free_port); start_monitors "$dir"
#   start_server "$dir" "$port" --model ... || handle failure
#   check_capture "$dir" "$(capture_needed "$MAX_NUM_SEQS" "$spec")" || handle failure
#   for cell in $(cells "$REPEATS" "$CONCURRENCIES"); do run_cell "$dir" "$cell" "$port" benchmark.yaml "$(duration ...)"; done
#   stop_server; stop_monitors
# The caller owns the server flags, the variant list and the workload policy.
# Copy this file and host_load.sh next to the runner when deploying.

SERVER_PID=""
MONITOR_PIDS=""
AIPERF=${AIPERF:-$HOME/code/aiperf-venv/bin/aiperf}
SERVE_LIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# The server runs the vLLM tree at SOURCE with the venv's compiled extensions. FlashInfer's JIT needs
# ninja (from the venv) and nvcc on PATH.
serve_env() {
    local venv=$1 source=${2:-}
    export PATH=$venv/bin:$PATH:${CUDA_HOME:-/usr/local/cuda}/bin
    export PYTHONPATH=$source
    PYTHON=$venv/bin/python
}

# A port nobody listens on, so parallel servers on one host never share one.
free_port() {
    local port
    while true; do
        port=$((8800 + RANDOM % 1000))
        curl --silent --max-time 1 "http://127.0.0.1:$port/health" >/dev/null || { echo "$port"; return; }
    done
}

# Start `python -m SERVER_MODULE ARGS --port PORT` and wait until it is healthy. SERVER_MODULE defaults to
# vLLM's OpenAI server, set it to sglang.launch_server for SGLang (same --host, --port and /health).
# Returns 1 if the server exits or does not become healthy within STARTUP_TIMEOUT seconds.
start_server() {
    local dir=$1 port=$2
    shift 2
    local command=("$PYTHON" -m "${SERVER_MODULE:-vllm.entrypoints.openai.api_server}" "$@" --host 127.0.0.1 --port "$port")
    mkdir -p "$dir"
    { printf '%q ' "${command[@]}"; printf '\nPYTHONPATH=%s\n' "$PYTHONPATH"; } > "$dir/server-command.txt"
    [[ -z $PYTHONPATH ]] || git -C "$PYTHONPATH" log -1 --format='%H %cs %s' > "$dir/commit.txt" 2>/dev/null || true
    setsid "${command[@]}" > "$dir/server.log" 2>&1 &
    SERVER_PID=$!
    local deadline=$((SECONDS + ${STARTUP_TIMEOUT:-2400}))
    until curl --silent --fail --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; do
        kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 20 "$dir/server.log"; SERVER_PID=""; return 1; }
        (( SECONDS < deadline )) || { echo "Server startup timed out" >&2; return 1; }
        sleep 5
    done
    curl --silent --fail "http://127.0.0.1:$port/server_info?config_format=json" > "$dir/server-info.json" || true
}

stop_server() {
    [[ -n $SERVER_PID ]] || return 0
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}

# FULL CUDA graphs must cover the largest decode step, max_num_seqs * (1 + K) tokens, or high
# concurrency runs eager. SPEC is the --speculative-config JSON, empty without speculation.
capture_needed() {
    local max_num_seqs=$1 spec=${2:-} k
    k=$(grep -o '"num_speculative_tokens": *[0-9]*' <<< "$spec" | grep -o '[0-9]*$' || true)
    echo $((max_num_seqs * (${k:-0} + 1)))
}

# Refuse to measure when the server captured fewer tokens than NEED. Writes DIR/capture-check.txt.
check_capture() {
    local dir=$1 need=$2 have
    have=$(grep -o "'max_cudagraph_capture_size': [0-9]*" "$dir/server.log" | tail -n1 | grep -o '[0-9]*$' || true)
    echo "capture need=$need have=${have:-none}" > "$dir/capture-check.txt"
    [[ -n $have && $have -ge $need ]]
}

# Cells r<repeat>-c<concurrency>. Even repeats run from high to low concurrency.
cells() {
    local repeats=$1 concurrencies=$2 repeat order concurrency
    for repeat in $repeats; do
        order=$concurrencies
        (( repeat % 2 )) || order=$(printf '%s\n' $concurrencies | sort -rn)
        for concurrency in $order; do echo "r$repeat-c$concurrency"; done
    done
}

# Render the AIPerf TEMPLATE for one cell and run it against PORT. The template uses __PORT__,
# __ARTIFACTS__, __CONCURRENCIES__ and __DURATIONS__, plus any KEY=VALUE pairs given as __KEY__.
run_cell() {
    local dir=$1 cell=$2 port=$3 template=$4 duration=$5
    shift 5
    local concurrency=${cell#*-c} config="$dir/configs/$cell.yaml" expr pair
    expr="s|__PORT__|$port|g; s|__ARTIFACTS__|$PWD/$dir/artifacts/$cell|g; s|__CONCURRENCIES__|$concurrency|g; s|__DURATIONS__|$duration|g"
    for pair in "$@"; do expr+="; s|__${pair%%=*}__|${pair#*=}|g"; done
    mkdir -p "$dir/configs"
    sed "$expr" "$template" > "$config"
    if grep -o '__[A-Z_]*__' "$config" | sort -u | grep .; then
        serve_log CELL_FAILED "$dir $cell: unrendered placeholders in $config"
        return 1
    fi
    serve_log CELL "$dir $cell"
    timeout "${CELL_TIMEOUT:-600}" "$AIPERF" profile --config "$config" > "$dir/$cell-client.log" 2>&1 &
    local client=$!
    # A crashed server leaves AIPerf waiting until its timeout, so stop it early.
    while kill -0 "$client" 2>/dev/null; do
        server_alive || { kill "$client" 2>/dev/null; serve_log SERVER_DIED "$dir $cell"; }
        sleep 5
    done
    wait "$client" || serve_log CELL_FAILED "$dir $cell"
}

server_alive() { [[ -n $SERVER_PID ]] && kill -0 "$SERVER_PID" 2>/dev/null; }

# Host CPU load (for the host_quiet gate) and GPU telemetry of the visible GPUs, until stop_monitors.
start_monitors() {
    local dir=$1
    mkdir -p "$dir"
    bash "$SERVE_LIB_DIR/host_load.sh" "$dir/host-load.txt" &
    MONITOR_PIDS+=" $!"
    nvidia-smi --query-gpu=timestamp,index,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used \
        --format=csv -l 5 -i "${CUDA_VISIBLE_DEVICES:-0}" > "$dir/gpu-telemetry.csv" 2>&1 &
    MONITOR_PIDS+=" $!"
}

stop_monitors() {
    [[ -z $MONITOR_PIDS ]] || kill $MONITOR_PIDS 2>/dev/null || true
    MONITOR_PIDS=""
}

serve_log() { printf '%s %s %s\n' "$1" "$2" "$(date -u +%FT%TZ)"; }
