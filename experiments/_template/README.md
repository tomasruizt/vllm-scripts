# A/B serving experiment template

Copy this folder to start a serving benchmark. It compares vLLM commits (arms) served with one built venv, on one GPU of a chg host.

```bash
make launch RUN_ID=myexp-20261219-a ARMS="main=<sha> pr=<sha>"  # deploys into ~/runs/<RUN_ID> and starts the job under chg
make wait RUN_ID=myexp-20261219-a            # in the background: fails if the job failed or died
make fetch-results RUN_ID=myexp-20261219-a   # into results/<RUN_ID>, without the bulky AIPerf exports
make summarize RUN_ID=myexp-20261219-a       # metrics.parquet, per-arm table and change vs the first arm
```

- [run.sh](run.sh): model, server flags, workload (concurrencies, repeats, duration per cell) and `arm_args()` for per-arm flags. Override its variables per launch with `JOB_ENV='CONCURRENCIES="1 64" DURATION=30'`.
- [benchmark.yaml](benchmark.yaml): the AIPerf cell, SPEED-Bench prompts by default. Don't use random-token prompts for speculative decoding.
- [summarize.py](summarize.py): one row per cell with the shared steady-window metrics and validity gates. Set `MAX_HOST_LOAD` for the host.
- [Makefile](Makefile): sets the host and the job, everything else comes from `benchmarking/remote.mk`.

Each arm commit must have the same compiled sources as `BUILT_TREE` (Python-only changes), otherwise `prepare_tree()` refuses and the arm needs its own build. Size the cells so each spends about 30 s in its steady window, and use a new `RUN_ID` for every attempt.
