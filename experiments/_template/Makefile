SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
# Copy this directory to start a serving experiment. Typical loop, one RUN_ID per attempt:
#   make launch RUN_ID=x ARMS="main=<sha> pr=<sha>"   (JOB_ENV='CONCURRENCIES="1 64" DURATION=30' to override run.sh)
#   make wait RUN_ID=x && make fetch-results RUN_ID=x && make summarize RUN_ID=x
REMOTE ?= RH-nm-frk-h100-01-preserve
DEPLOY_FILES := run.sh benchmark.yaml
ARMS ?=
JOB = bash run.sh $(ARMS)
include ../../benchmarking/remote.mk

.PHONY: summarize
summarize: require-run-id
	~/.venv/bin/python summarize.py results/$(RUN_ID)
