#!/bin/bash
# From-scratch carry test: one arm per 8-GPU A100 node (4 extraction servers + 4
# DDP trainers, ~68K tok/s), random init with the z-lab Qwen3-4B DFlash b16
# architecture, RFC speculators#979 optimizer (Muon), 2 epochs of data50k with a
# checkpoint every half epoch. Run from the experiment dir on each node:
#   ARM=carry CARRY_TOP_K=8 nohup bash scratch.sh > scratch_carry.log 2>&1 &
#   ARM=control CARRY_TOP_K=0 nohup bash scratch.sh > scratch_control.log 2>&1 &
set -euo pipefail
ulimit -n 65536
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=8
export SPEC_PY=${SPEC_PY:-$HOME/code/speculators-carry/.venv/bin/python}
export ARM CARRY_TOP_K
# The A100 default token budget (2048) queues the branch requests.
export SERVE_EXTRA="--max-num-batched-tokens 16384 ${SERVE_EXTRA:-}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NSERVE=4 SEQ_LEN=65536 EPOCHS=${EPOCHS:-2} LR=6e-4 \
    INIT=$PWD/scratch-init DATA=${DATA:-$PWD/data50k/prepared} \
    EXTRA_ARGS="--optimizer muon --muon-lr 3e-3 --memory-anchors sampled --memory-branches 40 --max-anchors 1536 --max-memory-rows 24576 --checkpoint-freq 0.5 --keep-mid-epoch-checkpoints --train-data-ratio 0.98 ${EXTRA_ARGS:-}" \
    bash train_arm.sh
