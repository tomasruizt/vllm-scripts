# Shared paths and recipe for the vLLM + Speculators online-training measurements (sourced by all scripts).
export ROOT=$HOME/code/specs-online-train            # speculators clone, venvs, prepared data
export SPEC_DIR=$ROOT/speculators
export LD_LIBRARY_PATH=$ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # libnuma for Mooncake on images without it
export SPEC_REV=40b77049                             # speculators main on 2026-12-08
export VLLM_PY=$ROOT/vllm-venv/bin/python
export SPEC_PY=$ROOT/spec-venv/bin/python
export DATA=$ROOT/data/tutorial_regen
export PROMPTS=$ROOT/data/tutorial_regen_prompts.jsonl
export LOADER_N=${LOADER_N:-800}                    # samples in the loader benchmark set (800: ~113 GB of hidden states)
export LOADER_DATA=$ROOT/data/tutorial_regen_$LOADER_N
export RUNS=$HOME/benchmarks/specs_online_train
export HF_HUB_CACHE=/dev/shm/tomasruizt/hub
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1               # all models are public, a stale saved token would give 401s
[ -d /data/hub ] && export HF_HUB_CACHE=/data/hub     # devpod: the node's model volume, keeps /dev/shm for hidden states
export HS_ROOT=/dev/shm/tomasruizt/hs
export TMPDIR=/dev/shm/tomasruizt/tmp              # /tmp has lock files owned by other users
mkdir -p "$TMPDIR"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$ROOT/vllm-venv/bin:$PATH                 # ninja for FlashInfer JIT (TP all-reduce)
export MODEL=${MODEL:-Qwen/Qwen3-8B}
export LAYERS="2 10 18 26 34"                      # aux_hidden_state_layer_ids in the released config.json

# vLLM flags shared by the extraction server and the plain-prefill baseline.
VLLM_COMMON=(--gpu-memory-utilization 0.85 --max-model-len 16385 --no-enable-prefix-caching
  --api-server-count 4 --disable-uvicorn-access-log)

# Trainer flags from the published train_command.txt of RedHatAI/Qwen3-8B-speculator.dflash2
# (block size, layers and target layers from the released config.json, the model card command disagrees with it).
TRAIN_RECIPE=(--verifier-name-or-path "$MODEL" --speculator-type dflash2 --block-size 8 --num-layers 5
  --target-layer-ids $LAYERS --total-seq-len 65536 --max-anchors 768 --no-sample-from-anchor
  --loss-fn '{"ce":0.1,"tv":0.9}' --per-position-loss-weight fixed-exp-decay --dflash-decay-gamma 4
  --optimizer muon --lr 6e-4 --muon-lr 7.5e-4 --muon-momentum 0.95 --muon-weight-decay 0.1 --muon-ns-steps 5
  --muon-adjust-lr-fn match_rms_adamw --selector-loss-alpha 0.1 --num-workers 16 --prefetch-factor 4
  --request-timeout 180 --max-retries 20)

log_elapsed() { echo "elapsed_time=$((SECONDS))s $*"; }

wait_health() {  # wait_health <port> <timeout_s>: fails early if SERVER_PID exits
  timeout "$2" bash -c "until curl -sf localhost:$1/health >/dev/null; do kill -0 ${SERVER_PID:-\$\$} || exit 1; sleep 5; done"
}

start_group() {  # start_group <log> <cmd...>: run a command in its own process group, sets SERVER_PID
  local log=$1; shift
  setsid "$@" > "$log" 2>&1 &
  SERVER_PID=$!
}

start_extract_server() {  # start_extract_server <port> <hs_dir> <prov_dir>
  mkdir -p "$2" "$3"
  start_group "$3/vllm.log" "$VLLM_PY" "$SPEC_DIR/scripts/launch_vllm.py" "$MODEL" --target-layer-ids $LAYERS \
    --hidden-states-path "$2" --provenance-dir "$3" ${LAUNCH_EXTRA:-} -- --port "$1" "${VLLM_COMMON[@]}" ${VLLM_EXTRA:-}
}

stop_server() {  # TERM the server's process group, KILL it after 60 s
  [ -n "${SERVER_PID:-}" ] || return 0
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
  timeout 60 tail --pid="$SERVER_PID" -f /dev/null || kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  SERVER_PID=
}

start_gpu_monitor() {  # start_gpu_monitor <csv>: GPU telemetry, plus host CPU load in host_load.txt next to it
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,clocks.sm,memory.used,temperature.gpu,clocks_event_reasons.active \
    --format=csv -lms 1000 -i "$CUDA_VISIBLE_DEVICES" > "$1" &
  GPU_MON=$!
  bash "$HOME/code/vllm-scripts/benchmarking/host_load.sh" "$(dirname "$1")/host_load.txt" 5 &
  HOST_MON=$!
  # Memory every 5 s: the cgroup's bytes in use (pods have a limit) and /dev/shm used in KB.
  while sleep 5; do
    echo "$(date -u +%FT%TZ) $(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo -) $(df --output=used /dev/shm | tail -1)"
  done > "$(dirname "$1")/mem.txt" &
  MEM_MON=$!
}

cleanup() { stop_server; kill ${GPU_MON:-} ${HOST_MON:-} ${MEM_MON:-} ${SCRAPER:-} 2>/dev/null || true; }
trap cleanup EXIT
