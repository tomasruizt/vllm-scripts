# Experiments

Each folder records one investigation: the code that produced its published numbers, as it was at the time. They are historical records, not examples. Many predate the shared infrastructure in [benchmarking/](../benchmarking/README.md) and handle servers, remote jobs and metrics by hand, which cost GPU hours when a server died silently. Don't copy their runner code.

Start a new serving experiment by copying [_template/](_template/): an A/B runner on `benchmarking/serve.sh` with AIPerf cells, host-load and GPU monitors, a capture check and a status line, launched, awaited and fetched with `benchmarking/remote.mk`, and summarized into a long-format `metrics.parquet`. Change the model, server flags, workload and arms there, and extend the shared code in `benchmarking/` when something generic is missing.

Keep generated outputs in the experiment's ignored `results/`, `plots/` and `report/` folders.
