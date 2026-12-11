#!/bin/bash
# Fine-tune the z-lab Qwen3-4B DFlash b16 drafter on simulated speculative rounds,
# with SoloSpec-style carry (CARRY_TOP_K=8) or without it (CARRY_TOP_K=0, control:
# same rounds and forced fork anchors). Run under `chg run --gpus 2` from the
# remote experiment dir: GPU 0 serves the extraction server, GPU 1 trains.
#   ARM=carry CARRY_TOP_K=8 bash train_arm.sh   (MAX_STEPS: cap a smoke run, EXTRA_ARGS: more train flags)
set -euo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }

ARM=${ARM:?}
CARRY_TOP_K=${CARRY_TOP_K:?}
STEPS_ARGS=${MAX_STEPS:+--max-steps $MAX_STEPS}  # unset: 1 epoch (sizes the lr schedule)
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-1}
INIT=${INIT:-$PWD/zlab-b16-spec}  # a dir with only config.json: random init
DATA=${DATA:-$PWD/data/prepared}
PORT=${PORT:-8200}
SEQ_LEN=${SEQ_LEN:-4096}  # tokens per packed batch (the recipe: 65536)
# perbranch: one request per branch, any backend. masked: one per document (flex).
EXTRACT=${EXTRACT:-perbranch}
SERVE_ARGS=(${SERVE_EXTRA:-})  # more extraction-server flags
MEMORY_ARGS=()
if [ "$EXTRACT" = masked ]; then
    SERVE_ARGS=(--hf-overrides '{"architectures": ["Qwen3ForBranchPrefill"]}' --attention-backend FLEX_ATTENTION)
    MEMORY_ARGS=(--memory-masked)
fi
OUT=$PWD/runs/$ARM
MODEL=Qwen/Qwen3-4B
LAYERS="2 10 18 26 34"  # the converted checkpoint's aux_hidden_state_layer_ids
# The first NSERVE GPUs serve (vLLM data parallel), the others train (DDP).
NSERVE=${NSERVE:-1}
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
GPU_SERVE=$(IFS=,; echo "${GPUS[*]:0:NSERVE}")
GPU_TRAIN=$(IFS=,; echo "${GPUS[*]:NSERVE}")
NTRAIN=$(( ${#GPUS[@]} - NSERVE ))
export SPECULATORS_VLLM_DP=$NSERVE

VLLM_PY=$HOME/code/vllm-carry/.venv/bin/python
SPEC_PY=${SPEC_PY:-$HOME/code/specs-online-train/spec-venv/bin/python}
SPEC=$HOME/code/speculators-carry
export PYTHONPATH=$SPEC/src:$SPEC/hs_connectors/src
export HS_CONNECTORS_BRANCH_PREFILL=1
mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES=$GPU_SERVE $VLLM_PY $SPEC/scripts/launch_vllm.py $MODEL \
    --hidden-states-path /tmp/carry_hs_$ARM --target-layer-ids $LAYERS --include-last-layer --provenance-dir "$OUT" \
    -- --port $PORT --block-size 16 --max-model-len 4096 --disable-uvicorn-access-log --data-parallel-size $NSERVE \
    "${SERVE_ARGS[@]}" > "$OUT/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
    kill -0 $SERVER || { echo "server died"; exit 1; }
    sleep 5
done
log "server up"

CUDA_VISIBLE_DEVICES=$GPU_TRAIN $SPEC_PY -m torch.distributed.run --standalone --nproc-per-node $NTRAIN \
    -m speculators.train \
    --speculator-type dflash --from-pretrained "$INIT" \
    --verifier-name-or-path $MODEL --data-path "$DATA" \
    --vllm-endpoint http://localhost:$PORT/v1 --on-missing generate \
    --simulated-memory "${MEMORY_ARGS[@]}" --memory-lookahead --carry-top-k "$CARRY_TOP_K" \
    --block-size 16 --total-seq-len $SEQ_LEN --epochs $EPOCHS $STEPS_ARGS \
    --lr "$LR" --scheduler-type cosine --scheduler-warmup-ratio 0.05 --seed 42 \
    --save-path "$OUT/checkpoints" ${EXTRA_ARGS:-} > "$OUT/train.log" 2>&1
log "TRAIN_DONE"
