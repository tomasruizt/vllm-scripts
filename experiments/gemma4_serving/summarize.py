"""Collect the AIPerf cells of one run (all lanes, vLLM and SGLang) into a long-format metrics.parquet."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarking.aiperf import gates, read_artifacts, server_stat, server_total, steady_window
from benchmarking.artifacts import write_parquet
from benchmarking.host_load import cell_span, peak_load, read_host_load

K = {"vllm_nosd": 0, "vllm_mtp5": 5, "vllm_dflash7": 7, "vllm_mtp5_av": 5, "vllm_dflash7_av": 7, "vllm_mtp5_av_ctx1536": 5, "vllm_dflash7_av_ctx1536": 7, "sglang_nosd": 0, "sglang_mtp5": 5}
# Server metric names per engine: preemptions (vLLM counter, SGLang retractions gauge), running and waiting requests (gauges).
NAMES = {
    "vllm": ("vllm:num_preemptions", "vllm:num_requests_running", "vllm:num_requests_waiting"),
    "sglang": ("sglang:num_retracted_reqs", "sglang:num_running_reqs", "sglang:num_queue_reqs"),
}
MAX_HOST_LOAD = 60  # busy CPU cores, five 1-GPU servers plus clients on one host
COLD_TTFT_MS = 10_000  # a request waited for kernel JIT on a server that was not warmed up


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gpu", required=True, help="e.g. H100 or B200, stored in every row")
    args = parser.parse_args()
    paths = sorted(args.root.glob("lane*/*/artifacts/r*/**/profile_export_aiperf.json"))  # w* cells are warmups
    rows = [load_cell(path, args.root, args.gpu) for path in paths]
    write_parquet(rows, args.root / "metrics.parquet")
    for row in rows:
        print(row["lane"], row["variant"], row["concurrency"], row["valid"], row["failed_gates"], row["throughput"], row["acceptance_length"])


def load_cell(path: Path, root: Path, gpu: str) -> dict:
    lane, variant, _, cell = path.relative_to(root).parts[:4]
    engine = variant.split("_")[0]
    artifacts = read_artifacts(path)
    summary = artifacts.summary
    metrics = artifacts.server["metrics"]
    phase = next(p for p in summary["input_config"]["phases"] if p["name"] == "profiling")
    concurrency = phase["concurrency"]
    records = artifacts.requests
    preemptions, running, waiting = NAMES[engine]
    row = dict(
        run_id=root.name, gpu=gpu, lane=lane, engine=engine, variant=variant, num_speculative_tokens=K[variant],
        repeat=int(cell[1:].split("-")[0]), concurrency=concurrency, requests=len(artifacts.completed), requests_target=None,
        cancelled=sum(r["metadata"].get("was_cancelled", False) for r in records),
        error_rate=summary.get("request_error_rate", {}).get("avg"),
        preemptions=preempted(metrics, preemptions),
        server_running_p50=server_stat(metrics, running, "p50"), server_waiting_p50=server_stat(metrics, waiting, "p50"),
        mean_input_tokens=summary.get("input_sequence_length", {}).get("avg"),
        mean_output_tokens=summary.get("output_sequence_length", {}).get("avg"),
        **steady_window(artifacts.completed, concurrency), acceptance_length=acceptance_length(engine, metrics, K[variant]),
        max_ttft_ms=summary.get("time_to_first_token", {}).get("max"),
        p50_ttft_ms=summary.get("time_to_first_token", {}).get("p50"),
        busy_sm_clock_mhz=busy_sm_clock(root / lane / variant / "gpu-telemetry.csv"),
        host_load_peak=peak_load(read_host_load(root / lane / variant / "host-load.txt"), *cell_span(records)),
        server_command=(root / lane / variant / "server-command.txt").read_text().strip(),
    )
    return row | gates(row, max_host_load=MAX_HOST_LOAD) | dict(cold_start=cold_start(row))


def busy_sm_clock(path: Path) -> float | None:
    """Mean SM clock over the samples with GPU utilization above 50%, to spot throttled GPUs."""
    clocks = [float(f[2].split()[0]) for f in (line.split(", ") for line in path.read_text().splitlines()[1:])
              if len(f) == 7 and f[5].rstrip(" %").isdigit() and int(f[5].rstrip(" %")) > 50]
    return sum(clocks) / len(clocks) if clocks else None


def cold_start(row: dict) -> bool:
    """One request waited for kernel JIT, unlike a queued cell where most requests wait."""
    return row["max_ttft_ms"] > COLD_TTFT_MS and row["max_ttft_ms"] > 20 * row["p50_ttft_ms"]


def preempted(metrics: dict, name: str) -> float:
    """vLLM counts preemptions, SGLang exports retracted requests as a gauge (use its max)."""
    return server_stat(metrics, name, "max") if metrics[name]["type"] == "gauge" else server_total(metrics, name)


def acceptance_length(engine: str, metrics: dict, k: int) -> float | None:
    """Tokens per verification step: vLLM from its counters, SGLang from its accept-length gauge."""
    if k == 0:
        return None
    if engine == "sglang":
        return server_stat(metrics, "sglang:spec_accept_length", "avg") if "sglang:spec_accept_length" in metrics else None
    drafts = server_total(metrics, "vllm:spec_decode_num_drafts")
    return 1 + server_total(metrics, "vllm:spec_decode_num_accepted_tokens") / drafts


if __name__ == "__main__":
    main()
