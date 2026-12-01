REMOTE ?= RH-nm-frk-h100-01-preserve
RUN_ID ?= run1
# The commit of vllm-project/vllm#71087 (branch tomasruizt:resolved-config-log) to test.
VLLM_COMMIT ?= d0eb013ae5
REMOTE_ROOT = experiments/resolved_config_log
REMOTE_VLLM = code/vllm-resolved-config-log
# Local checkout of the PR branch. Its uncommitted changes are applied on top of VLLM_COMMIT.
LOCAL_VLLM ?= $(HOME)/code/rh/vllm-resolved-config-log

.PHONY: sync run sweep wait fetch-results check

# Python-only change, so the venv with the precompiled wheel stays valid.
sync:
	ssh $(REMOTE) 'mkdir -p $(REMOTE_ROOT)'
	git -C $(LOCAL_VLLM) diff $(VLLM_COMMIT) > results/uncommitted.patch
	rsync -az run_remote.sh config_sweep.py results/uncommitted.patch $(REMOTE):$(REMOTE_ROOT)/
	ssh $(REMOTE) 'cd $(REMOTE_VLLM) && git fetch -q https://github.com/tomasruizt/vllm resolved-config-log && git checkout -q -f $(VLLM_COMMIT) && git clean -qfd vllm tests && git log -1 --format="%h %s" && if [ -s ~/$(REMOTE_ROOT)/uncommitted.patch ]; then git apply ~/$(REMOTE_ROOT)/uncommitted.patch; fi'

# Asynchronous. Pass CONFIGS="c01_fp8 c02_eagle3" to run a subset.
run: sync
	ssh -f $(REMOTE) 'cd $(REMOTE_ROOT) && mkdir -p results/$(RUN_ID) && nohup bash -lc "bash run_remote.sh $(RUN_ID) $(CONFIGS)" >> results/$(RUN_ID)/job.log 2>&1 < /dev/null &'

# Builds only the config (no model load) for the cases in config_sweep.py. Asynchronous.
# The GPUs are reserved so that vLLM detects the CUDA platform, as in a real server.
sweep: sync
	ssh -f $(REMOTE) 'cd $(REMOTE_ROOT) && mkdir -p results/$(RUN_ID) && nohup bash -lc "chg run --gpus 2 --timeout 30m --note resolved-config-sweep -- ~/$(REMOTE_VLLM)/.venv/bin/python config_sweep.py results/$(RUN_ID); echo SWEEP_DONE" > results/$(RUN_ID)/job.log 2>&1 < /dev/null &'

wait:
	ssh $(REMOTE) 'timeout 3000 bash -c "until grep -q ALL_CONFIGS_DONE $(REMOTE_ROOT)/results/$(RUN_ID)/job.log; do sleep 10; done"; grep "exit=\|ALL_CONFIGS_DONE" $(REMOTE_ROOT)/results/$(RUN_ID)/job.log'

fetch-results:
	mkdir -p results/$(RUN_ID)
	rsync -az --exclude 'llama_small_broken_generation_config' $(REMOTE):$(REMOTE_ROOT)/results/$(RUN_ID)/ results/$(RUN_ID)/

check:
	bash check.sh $(RUN_ID) | tee results/$(RUN_ID)/comparison.md
