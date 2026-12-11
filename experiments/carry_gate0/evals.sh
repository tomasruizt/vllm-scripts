#!/bin/bash
# AL evals (K=15, 100 GSM8K + 100 HumanEval) in parallel, one GPU per case. Run from
# the remote experiment dir (~/code/carry-exp), with carry_run.py (= run.py) in TREE:
#   CASES="run_id:drafter_dir:carry_top_k ..." [RUN_ARGS=--no-thinking] nohup bash evals.sh > evals.log 2>&1 &
set -uo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
TREE=$HOME/code/vllm-carry
export CUDA_HOME=/usr/local/cuda-13.0 VLLM_DISABLE_COMPILE_CACHE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=8
mkdir -p results

evaluate() {  # gpu run_id drafter_dir carry_top_k
    (cd "$TREE" && CUDA_VISIBLE_DEVICES=$1 VLLM_DFLASH_CARRY_TOP_K=$4 .venv/bin/python carry_run.py \
        --out-dir "$OLDPWD/results/$2" --drafter "$3" ${RUN_ARGS:-} > "$OLDPWD/results/$2.log" 2>&1)
    log "evaluated $2 exit=$?"
}

gpu=${GPU0:-0}  # first GPU, to run two batches side by side
for case in $CASES; do
    IFS=: read -r run_id drafter top_k <<< "$case"
    evaluate $gpu "$run_id" "$drafter" "$top_k" &
    gpu=$((gpu + 1))
done
wait
log EVALS_DONE
