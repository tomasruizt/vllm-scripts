SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
REMOTE ?= RH-nm-frk-h100-01-preserve
VLLM_ROOT ?= ~/code/vllm-topk-max
RUN_DIR ?= ~/runs/flashinfer-top-k-max
PY := $(VLLM_ROOT)/.venv/bin/python
SSH := ssh -T -o BatchMode=yes
TESTS := tests/v1/worker/test_gpu_sampler_flags.py \
	tests/v1/sample/test_topk_topp_sampler.py::TestFlashInferDistributionMatch

.PHONY: launch-tests launch-bench launch-e2e launch-accuracy launch-check fetch-results status
launch-tests:
	$(SSH) $(REMOTE) 'mkdir -p $(RUN_DIR) && cd $(VLLM_ROOT) && setsid nohup bash -c "export CUDA_HOME=/usr/local/cuda-13.0 PATH=$(VLLM_ROOT)/.venv/bin:\$$PATH; chg run --gpus 1 --timeout 60m --note top-k-max-tests -- $(PY) -m pytest -q $(TESTS); echo TESTS_DONE exit=\$$?" > $(RUN_DIR)/tests.log 2>&1 < /dev/null &'

launch-bench:
	scp -q bench.py $(REMOTE):$(RUN_DIR)/
	$(SSH) $(REMOTE) 'cd $(RUN_DIR) && setsid nohup bash -c "export CUDA_HOME=/usr/local/cuda-13.0 PATH=$(VLLM_ROOT)/.venv/bin:\$$PATH; chg run --gpus 1 --timeout 60m --note top-k-max-bench -- $(PY) bench.py --vllm-root $(VLLM_ROOT) --out results/bench.parquet; echo BENCH_DONE exit=\$$?" > bench.log 2>&1 < /dev/null &'

# Server runners: launch-e2e, launch-accuracy, launch-check (ARGS="<main-sha> <pr-sha>").
# Each ships the shared server lifecycle (benchmarking/serve.sh) with it.
launch-e2e launch-accuracy launch-check: launch-%:
	scp -q $*.sh common.sh ../../benchmarking/serve.sh ../../benchmarking/host_load.sh $(REMOTE):$(RUN_DIR)/
	$(SSH) $(REMOTE) 'cd $(RUN_DIR) && setsid nohup bash -c "chg run --gpus 1 --timeout 60m --note top-k-max-$* -- bash $*.sh $(ARGS); echo DONE exit=\$$?" > $*.log 2>&1 < /dev/null &'

fetch-results:
	mkdir -p results
	scp -q $(REMOTE):$(RUN_DIR)/results/bench.parquet results/
	rsync -a $(REMOTE):$(RUN_DIR)/results/*.json $(REMOTE):$(RUN_DIR)/logs results/ 2>/dev/null || true

status:
	$(SSH) $(REMOTE) 'tail -n 5 $(RUN_DIR)/tests.log $(RUN_DIR)/bench.log 2>/dev/null'
