SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
# All long steps run detached on the host. Wait for SETUP_DONE in setup.log and DONE in each run's run.log.
# POD=<box> targets a k8s cluster (KCTX) instead of the ssh HOST. The box is a CPU pod (make box NODE=a100-01) that holds
# the node's volume for setup, sync and results. Each run is its own GPU pod (gpu_run.yaml) that exits when the
# script ends, so the GPUs are released with it. Pods have no rsync or chg, so files go through tar.
HOST ?= RH-nm-frk-h100-01-preserve
POD ?=
KCTX ?= pirate
REMOTE := code/vllm-scripts/experiments/specs_online_train
RUNS := benchmarks/specs_online_train
RUN_ID ?= $(shell date +%Y%m%d-%H%M)
NGPUS = $(if $(filter run27,$@),8,$(if $(filter run24,$@),5,$(if $(filter run14 run16 run19 run21 run26 run28 run29,$@),4,$(if $(filter run3 run5 run8 run9 run10 run22,$@),2,1))))
RUN_SCRIPTS := run1 run2 run3 run4 run5 run6 run7 run8 run9 run10 run11 run12 run13 run14 run15 run16 run17 run18 run19 run20 run21 run22 run23 run24 run25 run26 run27 run28 run29

ifeq ($(POD),)
RSH = ssh $(HOST)
SYNC = rsync -a --exclude results --exclude plots --exclude report ./ $(HOST):$(REMOTE)/ && rsync -a ../../benchmarking/host_load.sh $(HOST):code/vllm-scripts/benchmarking/
FETCH = rsync -a --exclude '*.safetensors' --exclude ckpt $(HOST):$(RUNS)/ results/
RUN_CMD = $(RSH) 'cd ~ && D=~/$(RUNS)/$@-$(RUN_ID); test ! -e $$D && mkdir -p $$D && cd $(REMOTE) && setsid -f chg run $(or $(CHG_GPUS),--gpus $(NGPUS)) --timeout $(if $(filter run19 run29,$@),90m,60m) --note specs-$@ -- env $(EXTRA_ENV) bash $@.sh $$D > $$D/run.log 2>&1 < /dev/null; echo $$D'
else
K := kubectl --context $(KCTX)
# Only the tar pipe forwards stdin (-i): with it, kubectl exec stays attached to detached jobs.
RSH = $(K) exec $(POD) -- bash -c
SYNC = COPYFILE_DISABLE=1 tar --no-xattrs -cf - --exclude results --exclude plots --exclude report . -C ../../benchmarking host_load.sh | $(K) exec -i $(POD) -- bash -c 'mkdir -p ~/$(REMOTE) ~/code/vllm-scripts/benchmarking && tar xf - -C ~/$(REMOTE) && mv ~/$(REMOTE)/host_load.sh ~/code/vllm-scripts/benchmarking/'
FETCH = $(RSH) 'tar cf - -C ~/$(RUNS) --exclude "*.safetensors" --exclude ckpt .' | tar xf - -C results
NODE ?= $(shell $(K) get pod $(POD) -o jsonpath='{.spec.nodeName}')
IMAGE = $(shell $(K) get pod $(POD) -o jsonpath='{.spec.containers[0].image}')
# Loader benchmarks keep ~113 GB of hidden states plus the slots in /dev/shm and need CPUs, not GPUs.
SHM_GI = $(if $(filter run11 run12 run15 run17 run18,$@),192,$(if $(filter run24,$@),900,$(shell echo $$((32 * $(NGPUS))))))
RUN_VARS = s|__NAME__|specs-$@-$(RUN_ID)|; s|__NODE__|$(NODE)|; s|__IMAGE__|$(IMAGE)|; s|__REMOTE__|$(REMOTE)|; \
  s|__DIR__|~/$(RUNS)/$@-$(RUN_ID)|g; s|__ENV__|env $(EXTRA_ENV)|; s|__SCRIPT__|$@.sh|; s|__DEADLINE__|$(DEADLINE_S)|; \
  s|__CVD__|$(shell seq 0 $$(($(NGPUS) - 1)) | paste -sd, -)|; s|__GPUS__|$(NGPUS)|; s|__CPU__|$(shell echo $$(($(CPUS_PER_GPU) * $(NGPUS))))|; \
  s|__MEM__|$(shell echo $$(($(SHM_GI) + 128)))Gi|; s|__SHM__|$(SHM_GI)Gi|; s|__PVC__|models-$(firstword $(subst ., ,$(NODE)))|
DEADLINE_S ?= 7200
CPUS_PER_GPU ?= 32
RUN_CMD = sed '$(RUN_VARS)' gpu_run.yaml | $(K) apply -f -
endif

.PHONY: sync setup box $(RUN_SCRIPTS) loader-bench status fetch-results clean
sync:
	$(SYNC)

setup: sync
	$(RSH) 'cd ~ && mkdir -p $(RUNS) && cd $(REMOTE) && setsid -f bash setup.sh > ~/$(RUNS)/setup.log 2>&1 < /dev/null'

# CPU pod on NODE with the node's model volume (create it first with find-gpu's stage-model.sh).
box:
	~/.agents/skills/find-gpu/scripts/devpod.sh up $(KCTX) $(NODE) 0 $(POD)

# run1: producer alone (1 GPU). run2: trainer alone, synthetic data (1 GPU). run3: end-to-end 1 vLLM + 1 trainer GPU.
$(RUN_SCRIPTS): sync
	$(RUN_CMD)

status:
	$(if $(POD),$(K) get pods -l app=specs-run;) $(RSH) 'tail -n 3 ~/$(RUNS)/setup.log 2>/dev/null; for f in ~/$(RUNS)/run*/run.log; do echo "== $$f"; tail -n 3 $$f; done'

fetch-results:
	mkdir -p results
	$(FETCH)

# Finished run pods keep their logs until deleted. The box stays.
clean:
	$(K) delete pod -l app=specs-run --field-selector=status.phase!=Running

# CPU only, no chg reservation: needs the hidden states from `make run11`.
loader-bench: sync
	$(RSH) 'cd ~ && D=~/$(RUNS)/loader-$(RUN_ID); test ! -e $$D && mkdir -p $$D && cd $(REMOTE) && setsid -f bash loader_bench.sh $$D > $$D/run.log 2>&1 < /dev/null; echo $$D'
