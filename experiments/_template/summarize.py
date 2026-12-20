"""Collect the A/B cells of one run.sh run into metrics.parquet and compare every arm with the first (baseline).

Usage: summarize.py results/<RUN_ID>
"""

import argparse
from pathlib import Path
import re
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import cell_metrics, gates, read_artifacts
from benchmarking.artifacts import write_parquet
from benchmarking.host_load import Sample, cell_span, peak_load, read_host_load

MAX_HOST_LOAD = 24  # busy CPU cores: one server plus the AIPerf client, set it per host and workload

ARMS_SQL = """
SELECT concurrency AS c, arm, count(*) AS n, round(median(mean_tpot_ms), 2) AS tpot_ms, round(median(throughput)) AS tput,
       round(median(mean_ttft_ms), 1) AS ttft_ms, round(max(host_load_peak), 1) AS host_load_max
FROM rows WHERE valid GROUP BY ALL ORDER BY c, arm"""

CHANGE_SQL = """
WITH m AS (SELECT concurrency, arm, median(mean_tpot_ms) AS tpot, median(throughput) AS tput FROM rows WHERE valid GROUP BY ALL)
SELECT b.concurrency AS c, b.arm, round(b.tpot - a.tpot, 3) AS tpot_delta_ms, round(100 * (b.tpot / a.tpot - 1), 2) AS tpot_change_pct,
       round(100 * (b.tput / a.tput - 1), 2) AS tput_change_pct
FROM m a JOIN m b USING (concurrency) WHERE a.arm = $baseline AND b.arm <> $baseline ORDER BY c, b.arm"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    host_load = read_host_load(args.root / "host-load.txt")
    paths = sorted(args.root.glob("r*-*/artifacts/*/**/profile_export_aiperf.json"))
    rows = [load_cell(path, args.root, host_load) for path in paths]
    write_parquet(rows, args.root / "metrics.parquet")
    baseline = (args.root / "arms.txt").read_text().split()[0]
    duckdb.sql(f"CREATE VIEW rows AS SELECT * FROM '{args.root / 'metrics.parquet'}'")
    duckdb.sql("SELECT session, concurrency, failed_gates FROM rows WHERE NOT valid").show()
    duckdb.sql(ARMS_SQL).show()
    print(f"change vs {baseline}")
    duckdb.sql(CHANGE_SQL.replace("$baseline", f"'{baseline}'")).show()


def load_cell(path: Path, root: Path, host_load: list[Sample]) -> dict:
    session, _, cell = path.relative_to(root).parts[:3]
    repeat, arm = re.fullmatch(r"r(\d+)-(.+)", session).groups()
    artifacts = read_artifacts(path)
    row = dict(session=session, arm=arm, repeat=int(repeat), commit=(root / session / "commit.txt").read_text().split()[0],
               **cell_metrics(artifacts, int(cell.rsplit("-c", 1)[1])),
               host_load_peak=peak_load(host_load, *cell_span(artifacts.requests)))
    return row | gates(row, max_host_load=MAX_HOST_LOAD)


if __name__ == "__main__":
    main()
