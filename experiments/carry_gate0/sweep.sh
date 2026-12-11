#!/bin/bash
# Producer/consumer scaling sweep on one 8-GPU node: P vLLM data-parallel servers
# and C DDP trainers, MAX_STEPS steps of carry training at the 65K recipe shape each.
# Run from the experiment dir:   nohup bash sweep.sh "1 1" "2 1" ... > sweep.log 2>&1 &
set -uo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
ARGS="--optimizer adamw --memory-anchors sampled --memory-branches 40 --max-anchors 1536 --max-memory-rows 24576"
ulimit -n 65536

run() {  # P C
    local gpus
    gpus=$(seq -s, 0 $(( $1 + $2 - 1 )))
    CUDA_VISIBLE_DEVICES=$gpus NSERVE=$1 ARM=sw_p$1c$2 CARRY_TOP_K=8 SEQ_LEN=65536 \
        MAX_STEPS=${MAX_STEPS:-25} EXTRA_ARGS="$ARGS" bash train_arm.sh
    log "p=$1 c=$2 exit=$? $(summary runs/sw_p$1c$2/train.log $2)"
}

summary() {  # train.log C: medians over steps after the first 5
    local step wait
    step=$(median "$1" profile/step_ms)
    wait=$(median "$1" train/sim/features_wait_ms)
    echo "step_ms=$step features_wait_ms=$wait global_tok_s=$(( $2 * 65536 * 1000 / step ))"
}

median() {  # log key
    grep -o "$2=[0-9.e+-]*" "$1" | cut -d= -f2 | tail -n +6 | sort -g \
        | awk '{v[NR]=$1} END {printf "%.0f", NR ? v[int((NR+1)/2)] : 0}'
}

for cfg in "$@"; do
    run $cfg
done
log SWEEP_DONE
