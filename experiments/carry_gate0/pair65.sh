#!/bin/bash
# Carry vs control at the recipe batch shape (65K tokens/step, 1536 anchors, 40
# sampled anchors per document), both fine-tuned from the z-lab checkpoint for one
# epoch, then AL evals (K=15, 100 GSM8K + 100 HumanEval). Run from the remote
# experiment dir (~/code/carry-exp):   nohup bash pair65.sh > pair65.log 2>&1 &
set -uo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
ARGS="--optimizer adamw --memory-anchors sampled --memory-branches 40 --max-anchors 1536 --max-memory-rows 24576"
TREE=$HOME/code/vllm-carry

train() {  # arm carry_top_k
    chg run --gpus 2 --timeout 60m --note carry-pair65 -- bash -c \
        "ulimit -n 65536; ARM=$1 CARRY_TOP_K=$2 SEQ_LEN=65536 PORT=8240 EXTRA_ARGS='$ARGS' bash train_arm.sh"
    log "trained $1 exit=$?"
}

evaluate() {  # run_id drafter_dir carry_top_k
    (cd "$TREE" && PATH=$TREE/.venv/bin:$HOME/.local/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 \
        chg run --gpus 1 --timeout 60m --note carry-pair65-eval -- \
        env VLLM_DFLASH_CARRY_TOP_K=$3 python carry_run.py --out-dir "results/$1" \
        --drafter "$2" > "results/$1.log" 2>&1)
    log "evaluated $1 exit=$?"
}

train carry65 8
train control65 0
evaluate p65_carry_on "$PWD/runs/carry65/checkpoints/0" 8 &
evaluate p65_carry_off "$PWD/runs/carry65/checkpoints/0" 0 &
wait
evaluate p65_control "$PWD/runs/control65/checkpoints/0" 0
log PAIR_DONE
