"""Collect the AIPerf cells of one run into a long-format metrics.parquet."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import gates, read_artifacts, server_stat, server_total, steady_window
from benchmarking.artifacts import write_parquet
from benchmarking.host_load import cell_span, peak_load, read_host_load

VARIANTS = {"nosd": (0, False), "mtp5": (5, False), "mtp5_av": (5, True), "dflash2": (7, False), "dflash2_av": (7, True),
            "mtp4": (4, False), "dflash2_k4_pr": (4, False), "dflash2_k4_hcmean": (4, False)}
MAX_HOST_LOAD = 40  # busy CPU cores, two TEP4 servers plus clients on a 160-core host


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/artifacts/*/**/profile_export_aiperf.json"))
    rows = [load_cell(path, args.root) for path in paths]
    write_parquet(rows, args.root / "metrics.parquet")
    for row in rows:
        print(row["variant"], row["concurrency"], row["valid"], row["failed_gates"], row["acceptance_length"])


def load_cell(path: Path, root: Path) -> dict:
    variant, _, cell = path.relative_to(root).parts[:3]
    k, av = VARIANTS[variant]
    artifacts = read_artifacts(path)
    summary = artifacts.summary
    metrics = artifacts.server["metrics"]
    phase = next(p for p in summary["input_config"]["phases"] if p["name"] == "profiling")
    concurrency = phase["concurrency"]
    records = artifacts.requests
    row = dict(
        run_id=root.name, variant=variant, num_speculative_tokens=k, av_enabled=av,
        repeat=int(cell[1:].split("-")[0]) if cell.startswith("r") else 1,
        concurrency=concurrency, requests=len(artifacts.completed), requests_target=None,
        cancelled=sum(r["metadata"].get("was_cancelled", False) for r in records),
        error_rate=summary.get("request_error_rate", {}).get("avg"),
        preemptions=server_total(metrics, "vllm:num_preemptions"),
        server_running_p50=server_stat(metrics, "vllm:num_requests_running", "p50"),
        server_waiting_p50=server_stat(metrics, "vllm:num_requests_waiting", "p50"),
        mean_input_tokens=summary.get("input_sequence_length", {}).get("avg"),
        mean_output_tokens=summary.get("output_sequence_length", {}).get("avg"),
        **steady_window(artifacts.completed, concurrency), **spec_counts(metrics, k),
        host_load_peak=peak_load(read_host_load(host_load_path(root, variant)), *cell_span(records)),
        server_command=(root / variant / "server-command.txt").read_text().strip(),
    )
    return row | gates(row, max_host_load=MAX_HOST_LOAD)


def host_load_path(root: Path, variant: str) -> Path:
    """Per-variant log from benchmarking/serve.sh, or the per-lane log of runs before it."""
    if (root / variant / "host-load.txt").exists():
        return root / variant / "host-load.txt"
    lane = 1 if variant.startswith("mtp") or variant.endswith("hcmean") else 0
    return root / f"host-load-lane{lane}.txt"


def spec_counts(metrics: dict, k: int) -> dict:
    names = ("drafts", "draft_tokens", "verified_tokens", "accepted_tokens")
    if k == 0:
        return {f"num_{name}": None for name in names} | dict(acceptance_length=None, verified_per_step=None)
    counts = {f"num_{name}": server_total(metrics, f"vllm:spec_decode_num_{name}") for name in names}
    steps = counts["num_drafts"]
    return counts | dict(acceptance_length=1 + counts["num_accepted_tokens"] / steps,
                         verified_per_step=counts["num_verified_tokens"] / steps)


if __name__ == "__main__":
    main()
