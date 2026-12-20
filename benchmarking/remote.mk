# Remote benchmark jobs on SSH hosts with canhazgpu (chg). Include it from an experiment Makefile:
#   REMOTE := RH-nm-frk-h100-01-preserve
#   DEPLOY_FILES := run.sh benchmark.yaml
#   JOB := bash run.sh main=<sha> pr=<sha>
#   include ../../benchmarking/remote.mk
# and run, with one new RUN_ID per attempt (deploy refuses an existing run directory):
#   make launch RUN_ID=x    copy DEPLOY_FILES and benchmarking/ into ~/runs/x, start JOB there under chg run
#   make wait RUN_ID=x      block until the job ends, fail if it failed or died (run it in the background)
#   make status RUN_ID=x    status line and log tail
#   make fetch-results RUN_ID=x    rsync the run directory into results/x, without the bulky AIPerf exports
#   make stop RUN_ID=x      SIGTERM the job, its runner stops the server and chg releases the GPUs
# JOB runs in the run directory, so it finds DEPLOY_FILES there and the shared scripts in benchmarking/.
# It must not contain single quotes, put longer commands into a script. REMOTE=local runs on this machine
# (tests, dry runs), GPUS=0 skips the GPU reservation.

REMOTE_MK_DIR := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
SHARED_FILES := $(wildcard $(REMOTE_MK_DIR)/*.sh $(REMOTE_MK_DIR)/*.py)

REMOTE ?= RH-nm-frk-h100-01-preserve
RUN_ID ?=
RUN_ROOT ?= runs
RUN_DIR = $(RUN_ROOT)/$(RUN_ID)
DEPLOY_FILES ?=
JOB ?= bash run.sh
JOB_ENV ?=
GPUS ?= 1
GPU_IDS ?=
CHG_TIMEOUT ?= 2h
NOTE ?= $(RUN_ID)
WAIT_TIMEOUT ?= 86400
FETCH_EXCLUDE ?=

ifeq ($(REMOTE),local)
RSH := bash -c
DEST :=
else
RSH := ssh -n -o BatchMode=yes -o ServerAliveInterval=30 $(REMOTE)
DEST := $(REMOTE):
endif
CHG = $(if $(filter 0,$(GPUS)),,chg run $(if $(GPU_IDS),--gpu-ids $(GPU_IDS),--gpus $(GPUS)) --timeout $(CHG_TIMEOUT) --note "$(NOTE)" --)
JOB_SH = bash $(RUN_DIR)/benchmarking/job.sh
EXCLUDES := /benchmarking inputs.json profile_export_raw.jsonl gpu_telemetry_export.jsonl $(FETCH_EXCLUDE)

.PHONY: deploy launch wait status stop fetch-results require-run-id

deploy: require-run-id
	$(RSH) 'test ! -e $(RUN_DIR) && mkdir -p $(RUN_DIR)/benchmarking' || { echo "$(RUN_DIR) exists on $(REMOTE), use a new RUN_ID" >&2; exit 1; }
	rsync -a $(SHARED_FILES) $(DEST)$(RUN_DIR)/benchmarking/
	$(if $(DEPLOY_FILES),rsync -a $(DEPLOY_FILES) $(DEST)$(RUN_DIR)/)

launch: deploy
	$(RSH) '$(JOB_SH) start $(RUN_DIR) -- $(if $(JOB_ENV),env $(JOB_ENV)) $(CHG) $(JOB)'

wait: require-run-id
	$(RSH) '$(JOB_SH) wait $(RUN_DIR) $(WAIT_TIMEOUT)'

status: require-run-id
	$(RSH) '$(JOB_SH) status $(RUN_DIR)'

stop: require-run-id
	$(RSH) '$(JOB_SH) stop $(RUN_DIR)'

fetch-results: require-run-id
	mkdir -p results/$(RUN_ID)
	rsync -a $(addprefix --exclude=,$(EXCLUDES)) $(DEST)$(RUN_DIR)/ results/$(RUN_ID)/

require-run-id:
	@test -n "$(RUN_ID)" || { echo "set RUN_ID, one per attempt, e.g. RUN_ID=$(notdir $(CURDIR))-$$(date +%Y%m%d-%H%M)" >&2; exit 1; }
