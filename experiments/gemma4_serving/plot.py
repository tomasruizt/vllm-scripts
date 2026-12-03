"""Throughput-interactivity curves per GPU, and output cost ($ per 1M output tokens) against interactivity.

Cost per 1M output tokens = price per GPU-hour / (output tok/s per GPU * 3600) * 1e6, at each measured point.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gemma4-plot-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reporting.plots import aggregate_concurrency, plot_series, save_figure, scatter_series

HERE = Path(__file__).parent
STYLES = {
    "vllm_nosd": ("vLLM, no SD", "#64748b", "o"),
    "vllm_mtp5": ("vLLM, MTP K=5", "#d97706", "D"),
    "vllm_dflash7": ("vLLM, DFlash K=7", "#7c3aed", "^"),
    "vllm_mtp5_av": ("vLLM, MTP K=5 + AV", "#b91c1c", "P"),
    "vllm_dflash7_av": ("vLLM, DFlash K=7 + AV", "#db2777", "X"),
    "vllm_mtp5_av_ctx1536": ("vLLM, MTP K=5 + AV (profile ctx 1536)", "#7f1d1d", "*"),
    "vllm_dflash7_av_ctx1536": ("vLLM, DFlash K=7 + AV (profile ctx 1536)", "#9d174d", "h"),
    "sglang_nosd": ("SGLang, no SD", "#0891b2", "s"),
    "sglang_mtp5": ("SGLang, MTP K=5", "#16a34a", "v"),
}
# On-demand $/GPU-hour (Nov 2026 list prices): neo-cloud (Lambda/RunPod class) and AWS.
PRICES = {"neo-cloud": {"H100": 3.99, "B200": 6.99}, "AWS": {"H100": 6.88, "B200": 14.24}}
GPU_LINES = {"H100": "-", "B200": "--"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories with metrics.parquet")
    parser.add_argument("--output", type=Path, default=HERE / "plots")
    args = parser.parse_args()
    rows = load_rows([run / "metrics.parquet" for run in args.runs])
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    plot_pareto(rows, args.output / "throughput-interactivity")
    for market, prices in PRICES.items():
        plot_cost(rows, prices, args.output / f"cost-{market.lower()}", market)


def plot_pareto(rows: list[dict], stem: Path) -> None:
    gpus = sorted({r["gpu"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(1, len(gpus), figsize=(7.5 * len(gpus), 5.5), layout="constrained", squeeze=False, sharex=True, sharey=True)
    for ax, gpu in zip(axes[0], gpus):
        for variant, points in series(rows, gpu):
            label, color, marker = STYLES[variant]
            scatter_series(ax, points, "interactivity", "throughput", color=color, marker=marker, alpha=0.35, s=36)
            means = aggregate_concurrency(points, ["interactivity", "throughput"])
            plot_series(ax, means, "interactivity", "throughput", color=color, linewidth=2, label=label)
            for p in means:
                ax.annotate(f"c{p['concurrency']}", (p["interactivity"], p["throughput"]), xytext=(5, 5), textcoords="offset points", fontsize=7, color=color)
        style_axes(ax, f"Gemma 4 31B FP8 · 1x {gpu}", "Output throughput per GPU (tok/s)")
    for ax in axes[0][1:]:
        ax.set_ylabel("")  # shared y-axis
    save_figure(fig, stem)


def plot_cost(rows: list[dict], prices: dict[str, float], stem: Path, market: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for gpu in sorted({r["gpu"] for r in rows}, reverse=True):
        for variant, points in series(rows, gpu):
            label, color, marker = STYLES[variant]
            means = aggregate_concurrency(points, ["interactivity", "throughput"])
            for p in means:
                p["cost"] = prices[gpu] / (p["throughput"] * 3600) * 1e6
            plot_series(ax, means, "interactivity", "cost", color=color, marker=marker, linestyle=GPU_LINES[gpu], linewidth=2, label=f"{gpu} · {label}")
    price_note = ", ".join(f"{gpu} ${price}/h" for gpu, price in prices.items())
    style_axes(ax, f"Output cost · {market} on-demand ({price_note})", "$ per 1M output tokens")
    ax.set_yscale("log")
    save_figure(fig, stem)


def series(rows: list[dict], gpu: str) -> list[tuple[str, list[dict]]]:
    present = [(v, [r for r in rows if r["gpu"] == gpu and r["variant"] == v and r["usable"]]) for v in STYLES]
    return [(v, points) for v, points in present if points]


def style_axes(ax, title: str, ylabel: str) -> None:
    ax.set(title=title, xlabel="Interactivity: 1000 / mean TPOT (tok/s/user)", ylabel=ylabel)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)


def load_rows(paths: list[Path]) -> list[dict]:
    """Cells beyond the KV capacity queue requests by design, so queueing and saturation do not exclude a cell here.
    error_rate is in percent: one SPEED-Bench prompt (7.3k tokens) exceeds the 8k context with 1024 output tokens and is
    rejected by both engines, so large cells may contain that single error. The B200 pod has its own 32-core quota on a
    node shared with other tenants, so node-wide host load is not a contention signal there.
    Cells on a thermally throttled GPU (busy SM clock below 85% of the median for that GPU type) are excluded."""
    query = f"""SELECT gpu, variant, concurrency, throughput, 1000 / mean_tpot_ms AS interactivity,
                       cancelled = 0 AND error_rate < 1 AND window_s >= 5 AND (gpu = 'B200' OR host_load_peak <= 60) AND NOT cold_start AND throughput IS NOT NULL
                           AND busy_sm_clock_mhz >= 0.85 * median(busy_sm_clock_mhz) OVER (PARTITION BY gpu) AS usable
                FROM read_parquet({[str(p) for p in paths]}, union_by_name=true) ORDER BY concurrency"""
    output = subprocess.run(["duckdb", "-json", "-c", query], check=True, capture_output=True, text=True).stdout
    return json.loads(output)


if __name__ == "__main__":
    main()
