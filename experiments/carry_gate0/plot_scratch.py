"""Carry vs control trained from scratch: train loss per step (left) and eval AL per
checkpoint (right).
  python plot_scratch.py results/train_logs/{control,carry}.log plots/scratch.png
The AL comes from results/s_{control,carry_on,carry_off}_e{0,1} (al_compare.py)."""

import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from al_compare import per_request

COLORS = {"control": "#257de0", "carry": "#f47230"}
EVALS = {"control": "control", "carry on": "carry_on", "carry off": "carry_off"}


def main(control_log: str, carry_log: str, out: str) -> None:
    fig, (ax_loss, ax_al) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[2, 1])
    for arm, path in [("control", control_log), ("carry", carry_log)]:
        plot_loss(ax_loss, arm, parse_metrics(path))
    plot_al(ax_al)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def parse_metrics(path: str) -> dict[str, np.ndarray]:
    """Per-step train metrics of rank 0 (records start at train/loss) and val loss."""
    text = open(path).read()
    steps = [float(v) for v in re.findall(r"global_step=([0-9.]+)", text)]
    loss = [float(v) for v in re.findall(r"train/loss=([0-9.]+)", text)]
    val = [float(v) for v in re.findall(r"val/loss_epoch=([0-9.]+)", text)]
    return {"step": np.array(steps), "loss": np.array(loss), "val": np.array(val)}


def plot_loss(ax, arm: str, m: dict[str, np.ndarray]) -> None:
    color = COLORS[arm]
    ax.plot(m["step"], m["loss"], color=color, alpha=0.2, lw=0.8)
    ax.plot(m["step"], ema(m["loss"], 0.05), color=color, lw=2, label=f"{arm} (train, EMA)")
    val_steps = np.linspace(0, m["step"].max(), len(m["val"]) + 1)[1:]
    ax.scatter(val_steps, m["val"], color=color, s=40, zorder=3, edgecolor="white")
    ax.set(xlabel="step (262K tokens)", ylabel="loss", ylim=(0.55, 1.0))
    ax.set_title("Train loss (dots: val loss per epoch)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def plot_al(ax) -> None:
    for label, name in EVALS.items():
        al = [acceptance_length(f"results/s_{name}_e{e}") for e in (0, 1)]
        color = COLORS["control" if label == "control" else "carry"]
        face = "white" if label == "carry off" else color
        ax.plot([1, 2], al, color=color, ls="--" if label == "carry off" else "-", lw=1.5)
        ax.scatter([1, 2], al, s=50, color=face, edgecolor=color, zorder=3, label=label)
    ax.set(xticks=[1, 2], xticklabels=["1 epoch", "2 epochs"], xlim=(0.6, 2.4), ylabel="AL (K=15)")
    ax.set_title("Eval AL, GSM8K + HumanEval", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)


def acceptance_length(run_dir: str) -> float:
    t = per_request(run_dir)
    return 1 + t["acc"].sum() / t["rounds"].sum()


if __name__ == "__main__":
    main(*sys.argv[1:])
