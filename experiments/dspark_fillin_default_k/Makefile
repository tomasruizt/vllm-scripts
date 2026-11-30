REMOTE ?= RH-nm-ohio-b200-01
RUN_ID ?= run1
REMOTE_ROOT ?= benchmarks/dspark-fillin-k/$(RUN_ID)

.PHONY: fetch-results
fetch-results:
	mkdir -p results/$(RUN_ID)
	rsync -az --exclude 'inputs.json' --exclude '*.jsonl' $(REMOTE):$(REMOTE_ROOT)/ results/$(RUN_ID)/
