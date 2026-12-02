#!/usr/bin/env bash
# Latin square: lane i runs all variants on GPU GPUS[i], starting at variant i, so each GPU serves every
# variant once and the variants run side by side on different GPUs at any time.
# Usage, from the run directory: GPUS="0 1 2 3 4" launch.sh   (chg reserves the GPUs; set NO_CHG=1 in a pod)
set -euo pipefail
cd "${ROOT:?set ROOT}"
export ROOT VENVS
VARIANTS=(${VARIANTS:-vllm_nosd vllm_mtp5 vllm_dflash7 sglang_nosd sglang_mtp5})
read -ra gpus <<< "${GPUS:?set GPUS}"

lane() {
    local i=$1 gpu=${gpus[$1]} n=${#VARIANTS[@]} order=() j
    for ((j = 0; j < n; j++)); do order+=("${VARIANTS[(i + j) % n]}"); done
    mkdir -p "lane$i"
    if [[ -n ${NO_CHG:-} ]]; then
        (cd "lane$i" && ROOT=$PWD CUDA_VISIBLE_DEVICES=$gpu bash ../run.sh "${order[@]}")
    else
        (cd "lane$i" && ROOT=$PWD chg run --gpu-ids "$gpu" --wait 30m --timeout "${LANE_TIMEOUT:-150m}" --note "gemma4 serving lane$i" -- bash ../run.sh "${order[@]}")
    fi
}

for i in "${!gpus[@]}"; do lane "$i" > "lane$i.log" 2>&1 & done
wait
echo "ALL_DONE elapsed_time=${SECONDS}s"
