SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
REMOTE ?= RH-nma-h200-isolated-0-preserve
RUN_ID ?= qwen38-mtp-av-20261201
REMOTE_ROOT ?= /home/tomasruizt/runs/$(RUN_ID)
# Run directories plotted together, e.g. repeats of one setup.
RUN_IDS ?= $(RUN_ID)

.PHONY: deploy fetch-results summarize plot

# Copy the runner and the shared AIPerf dataset into a fresh run directory.
deploy:
	ssh $(REMOTE) 'test ! -e $(REMOTE_ROOT) && mkdir -p $(REMOTE_ROOT)'
	scp -q run.sh launch.sh benchmark.yaml ../../benchmarking/serve.sh ../../benchmarking/host_load.sh $(DATASET) $(REMOTE):$(REMOTE_ROOT)/

fetch-results:
	mkdir -p results
	ssh -T -o BatchMode=yes $(REMOTE) 'tar czf - --exclude="inputs.json" --exclude="profile_export_raw.jsonl" --exclude="gpu_telemetry_export.jsonl" --exclude="throughput_1k.jsonl" -C "$$(dirname "$(REMOTE_ROOT)")" "$(RUN_ID)"' | tar xzf - -C results

summarize:
	~/.venv/bin/python summarize.py results/$(RUN_ID)

plot:
	~/.venv/bin/python plot.py $(addprefix results/,$(RUN_IDS))
