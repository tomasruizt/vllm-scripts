# E2E A/B of vLLM PR #64735 against main on GLM-5.3-Flash with AV, on a chg host over SSH. See README.md.
# Typical: make host-setup, then make host-launch RUN_ID=..., make host-watch, make host-fetch-results summarize.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
RUN_ID ?= $(error set RUN_ID, one per attempt, e.g. RUN_ID=pr64735-h200-20261207-1)
DATASET ?= ../topk_topp_e2e/results/topk-e2e-vr-glm-20261124/throughput_1k.jsonl
REMOTE ?= RH-nm-frk-h200-03-preserve
WORK ?= /mnt/data/playground/tomasruizt/pr64735
COMMIT ?= 899943466f2da961fc8b31da38a951547966b749
HOST_ARMS ?= main pr pr main main pr
GPU_IDS ?= 4,5,6,7
SSH := ssh -T -n -o BatchMode=yes -o ConnectTimeout=10
HOST_FILES := run.sh host_setup.sh pr64735.patch benchmark.yaml ../../benchmarking/serve.sh ../../benchmarking/host_load.sh

.PHONY: host-setup host-setup-status host-launch host-status host-watch host-fetch-results summarize
host-setup:  # asynchronous, follow with host-setup-status
	$(SSH) $(REMOTE) 'mkdir -p $(WORK)/scripts'
	scp -q $(HOST_FILES) $(DATASET) $(REMOTE):$(WORK)/scripts/
	$(SSH) $(REMOTE) 'cd $(WORK) && setsid nohup bash -l scripts/host_setup.sh $(WORK) $(COMMIT) > setup.log 2>&1 < /dev/null &'

host-setup-status:
	$(SSH) $(REMOTE) 'tail -n 3 $(WORK)/setup.log; du -sh $$HF_HUB_CACHE/models--zai-org--GLM-5.3-Flash'

host-launch:
	scp -q $(HOST_FILES) $(REMOTE):$(WORK)/scripts/
	$(SSH) $(REMOTE) 'mkdir $(WORK)/$(RUN_ID) && cd $(WORK) && setsid nohup bash -lc "chg run --gpu-ids $(GPU_IDS) --timeout 3h --note \"PR 64735 A/B\" -- env ARMS=\"$(HOST_ARMS)\" OUT=$(WORK)/$(RUN_ID) SCRIPTS=$(WORK)/scripts DATASET=$(WORK)/scripts/throughput_1k.jsonl AIPERF=$(WORK)/aiperf-venv/bin/aiperf PYTHON=$(WORK)/vllm/.venv/bin/python PR_TREE=$(WORK)/pr-tree-$(RUN_ID) CUDA_HOME=/usr/local/cuda-13.0 PATH=$(WORK)/vllm/.venv/bin:/usr/local/cuda-13.0/bin:\$$PATH bash scripts/run.sh" > $(RUN_ID)/job.log 2>&1 < /dev/null &'

host-status:
	$(SSH) $(REMOTE) 'cd $(WORK)/$(RUN_ID) && tail -n 4 progress.txt; cat status.txt 2> /dev/null; tail -n 2 job.log'

host-watch:  # blocks until the job ends, run it in the background
	$(SSH) $(REMOTE) 'timeout 14400 bash -c "until test -f $(WORK)/$(RUN_ID)/status.txt; do sleep 30; done"; cat $(WORK)/$(RUN_ID)/status.txt; grep -E "FAIL|DIED|TOO_SMALL" $(WORK)/$(RUN_ID)/progress.txt || true'

host-fetch-results:
	mkdir -p results/$(RUN_ID)
	rsync -az --exclude 'profile_export_raw.jsonl' --exclude inputs.json --exclude '*telemetry*.jsonl' $(REMOTE):$(WORK)/$(RUN_ID)/ results/$(RUN_ID)/

summarize:
	~/.venv/bin/python summarize.py results/$(RUN_ID)
