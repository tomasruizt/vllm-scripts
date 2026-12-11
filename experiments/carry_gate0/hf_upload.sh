#!/bin/bash
# Upload the carry experiment's data and checkpoints from a pod (HF_TOKEN in env).
#   bash hf_upload.sh <arm: carry|control> [data]
set -uo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
HF=/data/home/code/speculators-carry/.venv/bin/hf
MODEL=tomasruiz/qwen3-4b-dflash-b16-carry-scratch
cd /data/home/code/carry-exp
up() {  # local_dir path_in_repo
    for attempt in 1 2 3; do
        $HF upload $MODEL "$1" "$2" --exclude optimizer_state_dict.pt --exclude scheduler_state_dict.pt \
            --commit-message "$2" > /dev/null && { log "uploaded $2"; return; }
        sleep $((attempt * 30))
    done
    log "FAILED $2"
}
if [ "${2:-}" = data ]; then
    $HF upload --repo-type dataset tomasruiz/qwen3-4b-dflash-carry-data data50k . \
        --include gsm8k.jsonl --include magpie.jsonl --include ultrachat.jsonl > /dev/null && log "uploaded data"
fi
up runs/$1_p96/checkpoints/0 seed42-2ep/$1/epoch1
up runs/$1_p96/checkpoints/1 seed42-2ep/$1/epoch2
up runs/$1_s1/checkpoints/epoch0_step282_model seed1-1ep/$1/step282
up runs/$1_s1/checkpoints/0 seed1-1ep/$1/epoch1
log UPLOAD_DONE
