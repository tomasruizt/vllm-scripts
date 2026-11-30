SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
REMOTE ?= RH-nm-ohio-b200-01
RUN_ID ?= $(error set RUN_ID, one per attempt, e.g. RUN_ID=av-chunk-cap-20261123-1)
# GPU:arm order. A Latin square: each GPU runs every arm once, and each repeat runs every arm on a different GPU.
SCHEDULE ?= 2:cap1g,cap8g,avoff 3:cap8g,avoff,cap1g 4:avoff,cap1g,cap8g
EXTRA_ENV ?=
RUN := runs/$(RUN_ID)
SSH := ssh -T -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30

.PHONY: launch status watch fetch-results summarize
launch:
	$(SSH) $(REMOTE) 'mkdir "$(RUN)"'  # fails if the run exists: pick a new RUN_ID
	scp -q run.sh ../av_alloc_headroom/make_prompts.py ../../benchmarking/host_load.sh $(REMOTE):"$(RUN)/"
	$(SSH) $(REMOTE) 'cd "$(RUN)" && HF_HOME=/data/tomasruizt/huggingface ~/.venv/bin/python make_prompts.py prompts mixed'
	$(SSH) $(REMOTE) 'cd "$(RUN)" && for s in $(SCHEDULE); do g=$${s%%:*} arms=$${s#*:}; setsid nohup chg run --gpu-ids $$g --timeout 2h --note "AV chunk cap E2E" -- env $(EXTRA_ENV) bash run.sh $$g "$${arms//,/ }" > job-gpu$$g.log 2>&1 < /dev/null & done; echo launched'

status:
	$(SSH) $(REMOTE) 'cd "$(RUN)"; for f in job-*.log; do echo "$$f: $$(grep CELL $$f | tail -n 1)"; done; cat failures.txt 2>/dev/null || true'

watch:
	$(SSH) $(REMOTE) 'cd "$(RUN)"; timeout 7200 bash -c "until test \$$(ls exit-code-*.txt 2>/dev/null | wc -l) -ge $(words $(SCHEDULE)); do sleep 30; done"; grep . exit-code-*.txt'

fetch-results:
	mkdir -p results/$(RUN_ID)
	rsync -az --exclude prompts --exclude inputs.json --exclude profile_export_raw.jsonl --exclude gpu_telemetry_export.jsonl $(REMOTE):$(RUN)/ results/$(RUN_ID)/

summarize:
	~/.venv/bin/python summarize.py results/$(RUN_ID)
