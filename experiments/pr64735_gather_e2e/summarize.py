"""Collect the main/pr AIPerf cells into one long-format metrics.parquet and print the per-concurrency gain."""

import argparse
from pathlib import Path
import re
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import gates, read_artifacts, server_stat, server_total, steady_window
from benchmarking.artifacts import write_parquet
from benchmarking.host_load import cell_span, peak_load, read_host_load

MAX_HOST_LOAD = 40  # busy CPU cores, one TP4 server plus client on a 160-core host

SUMMARY_SQL = """
WITH valid AS (SELECT * FROM rows WHERE valid AND repeat > 0)
SELECT concurrency AS c, arm, count(*) AS n, round(median(mean_tpot_ms), 3) AS tpot_ms, round(min(mean_tpot_ms), 3) AS tpot_min,
       round(max(mean_tpot_ms), 3) AS tpot_max, round(median(throughput)) AS tput, round(median(acceptance_length), 3) AS al,
       round(median(verified_per_step), 2) AS verified_per_step, round(median(step_ms), 3) AS step_ms
FROM valid GROUP BY ALL ORDER BY c, arm"""

GAIN_SQL = """
WITH m AS (SELECT concurrency, arm, median(mean_tpot_ms) AS tpot, median(step_ms) AS step FROM rows WHERE valid AND repeat > 0 GROUP BY ALL)
SELECT a.concurrency AS c, round(100 * (a.tpot / b.tpot - 1), 2) AS tpot_change_pct, round(a.step - b.step, 3) AS step_change_ms
FROM m a JOIN m b USING (concurrency) WHERE a.arm = 'pr' AND b.arm = 'main' ORDER BY c"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    paths = sorted(args.root.glob("r*-*/artifacts/*/**/profile_export_aiperf.json"))
    rows = [load_cell(path, args.root) for path in paths]
    write_parquet(rows, args.root / "metrics.parquet")
    duckdb.sql(f"CREATE VIEW rows AS SELECT * FROM '{args.root / 'metrics.parquet'}'")
    duckdb.sql("SELECT session, concurrency, valid, failed_gates FROM rows WHERE NOT valid").show()
    duckdb.sql(SUMMARY_SQL).show(max_width=250)
    duckdb.sql(GAIN_SQL).show()


def load_cell(path: Path, root: Path) -> dict:
    session, _, cell = path.relative_to(root).parts[:3]
    order, arm = re.fullmatch(r"r(\d+)-(\w+)", session).groups()
    repeat, concurrency = map(int, re.fullmatch(r"r(\d+)-c(\d+)", cell).groups())
    artifacts = read_artifacts(path)
    metrics = artifacts.server["metrics"]
    row = dict(session=session, order=int(order), arm=arm, repeat=repeat, concurrency=concurrency,
               requests=len(artifacts.completed), requests_target=None,
               cancelled=sum(r["metadata"].get("was_cancelled", False) for r in artifacts.requests),
               error_rate=artifacts.summary["request_error_rate"]["avg"],
               preemptions=server_total(metrics, "vllm:num_preemptions"),
               server_running_p50=server_stat(metrics, "vllm:num_requests_running", "p50"),
               server_waiting_p50=server_stat(metrics, "vllm:num_requests_waiting", "p50"),
               host_load_peak=peak_load(read_host_load(root / "host-load.txt"), *cell_span(artifacts.requests)),
               arm_check=(root / session / "arm-check.txt").read_text().strip(),
               **spec_counts(metrics), **steady_window(artifacts.completed, concurrency))
    # One verify step emits acceptance_length tokens per request, so TPOT * AL is the step time.
    row["step_ms"] = row["mean_tpot_ms"] * row["acceptance_length"] if row["mean_tpot_ms"] else None
    return row | gates(row, max_host_load=MAX_HOST_LOAD)


def spec_counts(metrics: dict) -> dict:
    counts = {name: server_total(metrics, f"vllm:spec_decode_num_{name}") for name in ("drafts", "verified_tokens", "accepted_tokens")}
    return dict(acceptance_length=1 + counts["accepted_tokens"] / counts["drafts"],
                verified_per_step=counts["verified_tokens"] / counts["drafts"])


if __name__ == "__main__":
    main()
