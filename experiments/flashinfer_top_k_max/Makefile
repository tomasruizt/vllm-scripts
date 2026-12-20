SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
# Jobs of vLLM PR #75385 on one H100, one RUN_ID per launch (see benchmarking/remote.mk), e.g.
#   make launch RUN_ID=topk-max-check-20261219 SCRIPT=check
#   make wait RUN_ID=topk-max-check-20261219 && make fetch-results RUN_ID=topk-max-check-20261219
# SCRIPT is tests, bench, e2e, accuracy or check, each runs on the main and PR commits.
REMOTE ?= RH-nm-frk-h100-01-preserve
MAIN_SHA ?= f943c94721
PR_SHA ?= 04bb436e36
SCRIPT ?= check
DEPLOY_FILES := common.sh tests.sh bench.sh bench.py e2e.sh accuracy.sh check.sh
JOB = bash $(SCRIPT).sh $(MAIN_SHA) $(PR_SHA)
CHG_TIMEOUT := 60m
include ../../benchmarking/remote.mk
