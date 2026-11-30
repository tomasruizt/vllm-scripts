"""Bar grid of per-position acceptance: one panel per category, positions on the x-axis.

Bars per position:
- P(accepted): pooled accepted_i / verify steps, from an AV-off run's per-request histograms.
  The bars sum to AL - 1.
- P(accepted | verified), optional: from an AV-on run's per-step accepted/verified arrays,
  steps with >= i accepted / steps with >= i verified.
Panels in descending AL, row-major.
Usage: python plot_accept.py <requests.jsonl> <out-stem> <title> [<AV-on requests.jsonl>]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reporting.plots import save_figure  # noqa: E402

NCOLS = 2
ACC, ACC_IF_VER = "P(accepted), AV off", "P(accepted | verified), AV on"
COLORS = {ACC: "#3182bd", ACC_IF_VER: "#9ecae1"}  # dark and light blue


def main(path: str, stem: str, title: str, av_path: str | None = None) -> None:
    rates = by_category(pd.read_json(path, lines=True), accept_rates)
    if av_path:
        av = by_category(pd.read_json(av_path, lines=True), accept_if_verified_rates)
        rates = {cat: r.merge(av[cat], on="pos") for cat, r in rates.items()}
    bars = [ACC] + ([ACC_IF_VER] if av_path else [])
    cats = sorted(rates, key=lambda c: -rates[c][ACC].sum())
    nrows = -(-len(cats) // NCOLS)
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(7 * NCOLS, 2.4 * nrows), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, cat in zip(axes.flat, cats):
        plot_panel(ax, rates[cat], cat, bars)
    for ax in axes.flat[len(cats):]:
        ax.set_visible(False)
    if len(bars) > 1:
        axes.flat[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.supxlabel("draft position")
    fig.supylabel("probability")
    save_figure(fig, stem, svg=True)


def by_category(df: pd.DataFrame, rates_fn) -> dict[str, pd.DataFrame]:
    rates = {cat: rates_fn(g) for cat, g in df.groupby("category")}
    rates["ALL"] = rates_fn(df)
    return rates


def accept_rates(requests: pd.DataFrame) -> pd.DataFrame:
    """Pooled P(draft i accepted) over all verify steps."""
    hist = np.stack(requests.histogram.to_numpy()).astype(float)  # [request, accepted count j]
    reach = hist[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:].sum(axis=0)  # steps with >= i accepted
    return pd.DataFrame({"pos": np.arange(1, len(reach) + 1), ACC: reach / hist.sum(), "n": len(requests)})


def accept_if_verified_rates(requests: pd.DataFrame) -> pd.DataFrame:
    """Pooled P(draft i accepted | draft i verified) from per-step arrays."""
    accepted = np.concatenate(requests.per_step_accepted.to_numpy())
    verified = np.concatenate(requests.per_step_verified.to_numpy())
    pos = np.arange(1, 16)
    rate = [(accepted >= i).sum() / (verified >= i).sum() for i in pos]
    return pd.DataFrame({"pos": pos, ACC_IF_VER: rate})


def plot_panel(ax, rates: pd.DataFrame, cat: str, bars: list[str]) -> None:
    width = 0.84 / len(bars)
    for i, metric in enumerate(bars):
        offset = (i - (len(bars) - 1) / 2) * width
        drawn = ax.bar(rates.pos + offset, rates[metric], width, color=COLORS[metric], label=metric)
        ax.bar_label(drawn, labels=[f"{p:.0%}" for p in rates[metric]], fontsize=7 if len(bars) == 1 else 5,
                     padding=1)
    ax.set_title(f"{cat} (n={rates.n.iloc[0]}, AL={1 + rates[ACC].sum():.2f})", fontsize=8, loc="left", pad=2)
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(rates.pos)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.4)


if __name__ == "__main__":
    main(*sys.argv[1:])
