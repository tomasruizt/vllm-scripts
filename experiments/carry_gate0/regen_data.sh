#!/bin/bash
# Regenerate Qwen3-4B responses (thinking on, generation-config sampling) for
# carry fine-tuning, then pack them with prepare-data. Run under
# `chg run --gpus 2` from the remote experiment dir (DP: data-parallel servers,
# REGEN: "dataset:documents ...", PREPARE=0: skip packing). Logs elapsed_time.
set -euo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }

VLLM_BIN=$HOME/code/vllm-carry/.venv/bin
SPEC_BIN=${SPEC_BIN:-$HOME/code/specs-online-train/spec-venv/bin}
export PYTHONPATH=$HOME/code/speculators-carry/src:$HOME/code/speculators-carry/hs_connectors/src
OUT=${OUT:-$PWD/data}
mkdir -p "$OUT"
# The pod caps threads: per-process pools sized to 256 cores exhaust it at DP 8.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=8
ulimit -n 65536

$VLLM_BIN/vllm serve Qwen/Qwen3-4B --port 8123 --data-parallel-size ${DP:-2} --api-server-count 2 \
    --max-model-len 4096 --disable-uvicorn-access-log > "$OUT/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
until curl -sf localhost:8123/health > /dev/null; do
    kill -0 $SERVER || { echo "server died"; exit 1; }
    sleep 5
done
log "server up"

regen() {  # dataset limit
    $SPEC_BIN/speculators regenerate-responses --dataset "$1" --limit "$2" \
        --endpoint http://127.0.0.1:8123/v1/chat/completions --concurrency ${CONC:-512} \
        --max-tokens 3072 --outfile "$OUT/$1.jsonl"
    log "regenerated $1"
}
for spec in ${REGEN:-magpie:3000 gsm8k:1500}; do
    regen "${spec%%:*}" "${spec#*:}" &
done
wait
log "REGEN_DONE"
[ "${PREPARE:-1}" = 1 ] || exit 0
bash "$(dirname "$0")/prepare_data.sh" "$OUT"
log "DATA_DONE"
