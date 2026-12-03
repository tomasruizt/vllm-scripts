SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
# H100 host with chg. B200 runs in a pirate pod, see pod.yaml and the pod-* targets.
REMOTE ?= RH-h100-3
DATA ?= /data/tomasruizt
VENVS ?= $(DATA)/gemma4-venvs
HF_HOME ?= $(DATA)/hub_cache
RUN_ID ?= gemma4-h100-smoke
REMOTE_ROOT ?= $(DATA)/runs/gemma4/$(RUN_ID)
GPUS ?= 0 1 2 3 4
GPU ?= H100
# SPEED-Bench throughput-1K with alternating categories, from interleave_dataset.py.
DATASET ?= results/throughput_1k_interleaved.jsonl
ENV := export VENVS=$(VENVS) HF_HOME=$(HF_HOME) ROOT=$(REMOTE_ROOT)
FILES := run.sh launch.sh setup.sh benchmark.yaml ../../benchmarking/serve.sh ../../benchmarking/host_load.sh

.PHONY: deploy setup launch status fetch-results summarize plot

# Copy the scripts and the SPEED-Bench throughput-1K prompts into a fresh run directory.
deploy:
	ssh $(REMOTE) 'test ! -e $(REMOTE_ROOT) && mkdir -p $(REMOTE_ROOT)'
	scp -q $(FILES) $(REMOTE):$(REMOTE_ROOT)/
	scp -q $(DATASET) $(REMOTE):$(REMOTE_ROOT)/throughput_1k.jsonl

# Asynchronous. Wait for SETUP_DONE in $(DATA)/gemma4-setup.log.
setup:
	scp -q setup.sh $(REMOTE):$(DATA)/gemma4-setup.sh
	ssh -f $(REMOTE) '$(ENV) && nohup bash $(DATA)/gemma4-setup.sh > $(DATA)/gemma4-setup.log 2>&1 < /dev/null &'

# Asynchronous. Pass e.g. CONCURRENCIES=4 DURATION=30 for a smoke run. Wait for ALL_DONE in launch.log.
launch:
	ssh -f $(REMOTE) '$(ENV) $(EXTRA_ENV) GPUS="$(GPUS)" $(if $(VARIANTS),VARIANTS="$(VARIANTS)") $(if $(CONCURRENCIES),CONCURRENCIES="$(CONCURRENCIES)") $(if $(DURATION),DURATION=$(DURATION)) && cd $(REMOTE_ROOT) && nohup bash launch.sh > launch.log 2>&1 < /dev/null &'

status:
	ssh $(REMOTE) 'cd $(REMOTE_ROOT) && tail -n 3 lane*.log launch.log'

fetch-results:
	mkdir -p results
	ssh -T $(REMOTE) 'tar czf - --exclude="inputs.json" --exclude="profile_export_raw.jsonl" --exclude="gpu_telemetry_export.jsonl" --exclude="throughput_1k.jsonl" -C "$$(dirname "$(REMOTE_ROOT)")" "$(RUN_ID)"' | tar xzf - -C results

summarize:
	~/.venv/bin/python summarize.py results/$(RUN_ID) --gpu $(GPU)

plot:
	~/.venv/bin/python plot.py $(addprefix results/,$(RUN_IDS))

# B200 on pirate. Asynchronous like the SSH targets: pod-setup, then pod-launch, wait for ALL_DONE in launch.log.
K := kubectl
POD := gemma4-b200
POD_ROOT = /models/runs/$(RUN_ID)

NGPU ?= 2  # pod.yaml asks for 5, b200-02 is shared and often has fewer free
pod:
	sed 's/nvidia.com\/gpu: 5/nvidia.com\/gpu: $(NGPU)/g; s/cpu: "80"/cpu: "$(shell echo $$((16 * $(NGPU))))"/g; s/memory: 600Gi/memory: $(shell echo $$((120 * $(NGPU))))Gi/g' pod.yaml | $(K) apply -f -
	$(K) wait --for=condition=Ready pod/$(POD) --timeout=600s

pod-setup:
	$(K) exec $(POD) -- mkdir -p /models/home
	$(K) cp setup.sh $(POD):/models/setup.sh
	$(K) exec $(POD) -- bash -c 'command -v uv || pip install -q uv; nohup bash /models/setup.sh > /models/setup.log 2>&1 &'

pod-launch:
	$(K) exec $(POD) -- bash -c 'test ! -e $(POD_ROOT) && mkdir -p $(POD_ROOT)'
	for f in $(FILES); do $(K) cp $$f $(POD):$(POD_ROOT)/$$(basename $$f); done
	$(K) cp $(DATASET) $(POD):$(POD_ROOT)/throughput_1k.jsonl
	$(K) exec $(POD) -- bash -c 'cd $(POD_ROOT) && export ROOT=$(POD_ROOT) $(EXTRA_ENV) NO_CHG=1 GPUS="$(GPUS)" $(if $(VARIANTS),VARIANTS="$(VARIANTS)") $(if $(CONCURRENCIES),CONCURRENCIES="$(CONCURRENCIES)") $(if $(DURATION),DURATION=$(DURATION)) && nohup bash launch.sh > launch.log 2>&1 < /dev/null &'

pod-status:
	$(K) exec $(POD) -- bash -c 'tail -n 2 /models/setup.log; cd $(POD_ROOT) 2>/dev/null && tail -n 3 lane*.log launch.log'

pod-fetch-results:
	mkdir -p results
	$(K) exec $(POD) -- tar czf - --exclude=inputs.json --exclude=profile_export_raw.jsonl --exclude=gpu_telemetry_export.jsonl --exclude=throughput_1k.jsonl -C /models/runs $(RUN_ID) | tar xzf - -C results
