"""Plot the throughput-interactivity curve (shared AIPerf report plot) and AL per concurrency."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qwen38-plot-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reporting.aiperf_report import draw
from reporting.plots import aggregate_concurrency, plot_series, save_figure, scatter_series

STYLES = {
    "nosd": ("No SD", "#64748b", "o", "-"),
    "mtp4": ("MTP K=4", "#d97706", "D", "-"),
    "mtp5": ("MTP K=5", "#d97706", "D", "--"),
    "mtp5_av": ("MTP K=5 + AV", "#d97706", "D", "-"),
    "dflash2": ("DFlash2 K=7", "#7c3aed", "^", "--"),
    "dflash2_av": ("DFlash2 K=7 + AV", "#7c3aed", "^", "-"),
    "dflash2_k4_pr": ("DFlash2 K=4, #66787 capture", "#db2777", "v", "--"),
    "dflash2_k4_hcmean": ("DFlash2 K=4, HC-mean capture", "#7c3aed", "^", "-"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="run directories with metrics.parquet, e.g. repeats of one setup")
    parser.add_argument("--output", type=Path, help="defaults to the first run directory")
    parser.add_argument("--title", default="Qwen3.8-Flash-Next-FP8 · 4x H200 TEP4 · SPEED-Bench throughput-1K")
    args = parser.parse_args()
    rows = load_rows([root / "metrics.parquet" for root in args.roots])
    output = args.output or args.roots[0]
    present = [v for v in STYLES if any(r["mode"] == v for r in rows)]
    series = [(v, STYLES[v][0], STYLES[v][1], STYLES[v][2]) for v in present]
    draw(rows, output, series=series, title=args.title, figsize=(9.5, 5.5))
    plot_acceptance_length(rows, present, output, args.title)


def plot_acceptance_length(rows: list[dict], variants: list[str], root: Path, title: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    for variant in variants:
        label, color, marker, linestyle = STYLES[variant]
        points = [r for r in rows if r["mode"] == variant and r["valid"] and r["acceptance_length"] is not None]
        if points:
            scatter_series(ax, points, "concurrency", "acceptance_length", color=color, marker=marker, alpha=0.4, s=42)
            means = aggregate_concurrency(points, ["acceptance_length"])
            plot_series(ax, means, "concurrency", "acceptance_length", label=label, color=color, linestyle=linestyle, linewidth=2)
    concurrencies = sorted({r["concurrency"] for r in rows})
    ax.set(title=title, xlabel="Concurrency", ylabel="AL (tokens per verification step)", xscale="log")
    ax.set_ylim(bottom=0)
    ax.set_xticks(concurrencies, labels=[str(c) for c in concurrencies])
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, root / "acceptance-length")


def load_rows(paths: list[Path]) -> list[dict]:
    query = f"""SELECT variant AS mode, 'main' AS cell, concurrency, valid, throughput,
                       1000 / mean_tpot_ms AS interactivity, acceptance_length
                FROM read_parquet({[str(p) for p in paths]}, union_by_name=true) ORDER BY concurrency"""
    output = subprocess.run(["duckdb", "-json", "-c", query], check=True, capture_output=True, text=True).stdout
    return json.loads(output)


if __name__ == "__main__":
    main()
