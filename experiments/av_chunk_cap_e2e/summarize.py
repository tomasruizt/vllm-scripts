"""Collect the AV chunk-cap E2E cells into one long-format parquet and print per-arm medians."""

import argparse
import json
from pathlib import Path
import re
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import gates, read_artifacts, server_stat, server_total, steady_window
from benchmarking.host_load import cell_span, peak_load, read_host_load

MAX_HOST_LOAD = 40  # busy CPU cores, 3 servers plus clients run concurrently on a 192-core host
MIN_WINDOW_S = 20

SUMMARY_SQL = """
SELECT concurrency AS c, arm, count(*) AS n, bool_and(valid) AS valid, round(median(throughput)) AS tput,
       round(min(throughput)) AS tput_min, round(max(throughput)) AS tput_max, round(median(mean_tpot_ms), 2) AS tpot_ms,
       round(median(acceptance_length), 3) AS al, round(median(server_running_avg), 1) AS running_avg,
       median(server_running_p50) AS running_p50, min(kv_tokens) AS kv_min, max(kv_tokens) AS kv_max,
       round(median(window_s), 1) AS window_s, max(host_load_peak) AS host_peak
FROM rows GROUP BY ALL ORDER BY c, arm"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [load_cell(path, args.root) for path in sorted(args.root.glob("r*-*/aiperf/c*/profile_export_aiperf.json"))]
    staged = args.root / "metrics.json"
    staged.write_text(json.dumps(rows) + "\n")
    duckdb.execute(f"COPY (SELECT * FROM read_json_auto('{staged}')) TO '{args.root / 'metrics.parquet'}' (FORMAT PARQUET)")
    print(f"{len(rows)} cells -> {args.root / 'metrics.parquet'}")
    duckdb.sql(f"CREATE VIEW rows AS SELECT * FROM '{args.root / 'metrics.parquet'}'")
    duckdb.sql(SUMMARY_SQL).show(max_width=250)


def load_cell(path: Path, root: Path) -> dict:
    session, _, cell = path.relative_to(root).parts[:3]
    repeat, arm = re.fullmatch(r"r(\d+)-(\w+)", session).groups()
    concurrency = int(cell.removeprefix("c"))
    artifacts = read_artifacts(path, phase_name="profiling")
    metrics = artifacts.server["metrics"]
    accepted = server_total(metrics, "vllm:spec_decode_num_accepted_tokens")
    drafts = server_total(metrics, "vllm:spec_decode_num_drafts")
    cancelled = sum(r["metadata"].get("was_cancelled", False) for r in artifacts.requests)
    gpu = (root / session / "gpu.txt").read_text().split()[0]
    row = dict(arm=arm, repeat=int(repeat), concurrency=concurrency, gpu=int(gpu), requests=len(artifacts.completed),
               requests_target=artifacts.summary["input_config"]["phases"][-1]["requests"], cancelled=cancelled,
               error_rate=artifacts.summary.get("request_error_rate", {}).get("avg", 0),
               preemptions=server_total(metrics, "vllm:num_preemptions"),
               server_running_p50=server_stat(metrics, "vllm:num_requests_running", "p50"),
               server_running_avg=server_stat(metrics, "vllm:num_requests_running", "avg"),
               server_waiting_p50=server_stat(metrics, "vllm:num_requests_waiting", "p50"),
               acceptance_length=1 + accepted / drafts if drafts else None,
               aiperf_output_tps=artifacts.summary["output_token_throughput"]["avg"],
               kv_tokens=kv_tokens((root / session / "server.log").read_text()),
               host_load_peak=peak_load(read_host_load(root / f"host-load-gpu{gpu}.txt"), *cell_span(artifacts.requests)),
               commit=(root / session / "commit.txt").read_text().strip(), **steady_window(artifacts.completed, concurrency))
    return row | gates(row, min_window_s=MIN_WINDOW_S, max_host_load=MAX_HOST_LOAD)


def kv_tokens(log: str) -> int:
    return int(re.search(r"GPU KV cache size: ([\d,]+) tokens", log)[1].replace(",", ""))


if __name__ == "__main__":
    main()
