SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
REMOTE ?= RH-nm-frk-h100-01-preserve
# vLLM worktree on the remote: SoloSpec PR #71887 plus the VLLM_CARRY_LOG patch.
TREE ?= code/vllm-carry
RUN_ID ?= zlab_b16_k15
RUN_ARGS ?=
RUN_ENV ?=
SSH := ssh -T -o BatchMode=yes -o ConnectTimeout=10

.PHONY: launch fetch-results analyze
launch:
	scp -q run.py $(REMOTE):"$(TREE)/carry_run.py"
	$(SSH) $(REMOTE) 'cd "$(TREE)" && mkdir -p results && test ! -e "results/$(RUN_ID)" && PATH=$$PWD/.venv/bin:$$HOME/.local/bin:$$PATH CUDA_HOME=/usr/local/cuda-13.0 setsid nohup bash -c "chg run --gpus 1 --timeout 60m --note carry-gate0 -- env $(RUN_ENV) python carry_run.py --out-dir results/$(RUN_ID) $(RUN_ARGS); echo RUN_EXIT=\$$?" > "results/$(RUN_ID).log" 2>&1 < /dev/null & echo launched'

fetch-results:
	mkdir -p results
	$(SSH) $(REMOTE) 'tar czf - -C "$(TREE)/results" "$(RUN_ID)" "$(RUN_ID).log" 2>/dev/null || tar czf - -C "$(TREE)/results" "$(RUN_ID)"' | tar xzf - -C results

analyze:
	~/.venv/bin/python analyze.py results/$(RUN_ID)
