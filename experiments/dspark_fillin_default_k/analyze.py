"""Collect every cell of a run into a long-format parquet and print the per-(model, tree, K) summary.

Cells are `<model>/k<K>[-<tree>]-<HHMMSS>`, K being a number or `auto` (unset). Spec-decode counters
come from AIPerf's server-metrics export (profiling phase only), so warmup is excluded.

Usage (from the vllm-scripts root): ~/.venv/bin/python experiments/dspark_fillin_default_k/analyze.py <run dir>
"""

import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import server_total  # noqa: E402

SUMMARY = """
with c as (pivot (select * from '{path}' where metric not like 'acc_pos_%') on metric using first(value))
select model, tree, k_requested, k, count(*) as cells, round(avg(acceptance_length), 3) as al,
  round(min(acceptance_length), 3) as al_min, round(max(acceptance_length), 3) as al_max,
  round(avg(output_tok_s)) as tok_s, round(avg(tpot_ms), 2) as tpot_ms, sum(errors) as errors
from c group by all order by all
"""


def main(run: Path) -> None:
    rows = [row for cell in sorted(run.glob("*/k*")) for row in cell_rows(cell)]
    pd.DataFrame(rows).to_parquet(run / "cells.parquet")
    print(duckdb.sql(SUMMARY.format(path=run / "cells.parquet")).df().to_string(index=False))


def cell_rows(cell: Path) -> list[dict]:
    art = cell / "aiperf"
    if not (art / "profile_export_aiperf.json").exists():
        return []
    server = json.loads((art / "server_metrics_export.json").read_text())["metrics"]
    per_pos = per_position(server, "vllm:spec_decode_num_accepted_tokens_per_pos")
    drafts = server_total(server, "vllm:spec_decode_num_drafts")
    accepted = server_total(server, "vllm:spec_decode_num_accepted_tokens")
    values = {
        "acceptance_length": 1 + accepted / drafts,
        "draft_acceptance_rate": accepted / server_total(server, "vllm:spec_decode_num_draft_tokens"),
        **{f"acc_pos_{p}": n / drafts for p, n in per_pos.items()},
        **client_values(json.loads((art / "profile_export_aiperf.json").read_text())),
    }
    parts = cell.name.split("-")
    key = dict(model=cell.parent.name, tree=parts[1] if len(parts) == 3 else "base",
               k_requested=parts[0][1:], k=len(per_pos), cell=cell.name)
    return [dict(key, metric=m, value=v) for m, v in values.items()]


def per_position(server: dict, name: str) -> dict[int, float]:
    series = server[name]["series"]
    return dict(sorted((int(s["labels"]["position"]), s["stats"]["total"]) for s in series))


def client_values(d: dict) -> dict:
    return {
        "output_tok_s": d["output_token_throughput"]["avg"],
        "tpot_ms": d["inter_token_latency"]["avg"],
        "ttft_ms": d["time_to_first_token"]["avg"],
        "requests": d["request_count"]["avg"],
        "total_output_tokens": d["total_osl"]["avg"],
        "errors": sum(e.get("count", 0) for e in d.get("error_summary") or []),
    }


if __name__ == "__main__":
    main(Path(sys.argv[1]))
