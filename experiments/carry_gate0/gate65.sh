#!/bin/bash
# Carry through a zero-initialized learned gate (mask + gate * (carry - mask)), at
# the pair65.sh recipe, then AL evals with the carry on and off. Run from the
# remote experiment dir:   nohup bash gate65.sh > gate65.log 2>&1 &
set -uo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
ARGS="--optimizer adamw --memory-anchors sampled --memory-branches 40 --max-anchors 1536 --max-memory-rows 24576 --carry-gate"
TREE=$HOME/code/vllm-carry
export SPEC_PY=${SPEC_PY:-$HOME/code/specs-online-train/spec-venv/bin/python}

chg run --gpus 2 --timeout 60m --note carry-gate65 -- bash -c \
    "ulimit -n 65536; ARM=gate65 CARRY_TOP_K=8 SEQ_LEN=65536 PORT=8240 EXTRA_ARGS='$ARGS' bash train_arm.sh"
log "trained gate65 exit=$?"

evaluate() {  # run_id drafter_dir carry_top_k
    (cd "$TREE" && PATH=$TREE/.venv/bin:$HOME/.local/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 \
        chg run --gpus 1 --timeout 60m --note carry-gate65-eval -- \
        env VLLM_DFLASH_CARRY_TOP_K=$3 python carry_run.py --out-dir "results/$1" \
        --drafter "$2" > "results/$1.log" 2>&1)
    log "evaluated $1 exit=$?"
}
evaluate g65_carry_on "$PWD/runs/gate65/checkpoints/0" 8 &
evaluate g65_carry_off "$PWD/runs/gate65/checkpoints/0" 0 &
wait
log GATE_DONE
