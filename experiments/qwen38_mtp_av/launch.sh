#!/usr/bin/env bash
# Wait until the previous run on this host released its GPUs, then run both lanes.
set -euo pipefail
cd "${ROOT:?set ROOT}"
export ROOT
WAIT_FOR=${WAIT_FOR:-}
[[ -z $WAIT_FOR ]] || until grep -q ALL_DONE "$WAIT_FOR"; do sleep 30; done
chg run --gpu-ids 0,1,2,3 --wait 30m --timeout 100m --note "qwen38 pr66787 lane0" -- \
    bash run.sh ${LANE0:-nosd dflash2_k4_pr} > lane0.log 2>&1 &
chg run --gpu-ids 4,5,6,7 --wait 30m --timeout 100m --note "qwen38 pr66787 lane1" -- \
    bash run.sh ${LANE1:-mtp4 dflash2_k4_hcmean} > lane1.log 2>&1
wait
echo ALL_DONE
