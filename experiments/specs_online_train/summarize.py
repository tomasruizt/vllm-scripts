"""Collect runs 1-3 from results/ into results/metrics.parquet (long format: run, mode, c, metric, value)."""

import json
import sys
from pathlib import Path

import pandas as pd


def main(results: Path) -> None:
    # Each run dir is found by the file its parser needs. Sweeps (runs 4, 5, 7) nest one producer run per variant.
    parsers = {"run*/points.csv": producer_rows, "run*/*/points.csv": producer_rows,
               "run2-*/bench.json": trainer_rows, "run[36]-*/train_metrics.jsonl": e2e_rows,
               "run14-v2/*/train_metrics.jsonl": e2e_rows, "run16-v2/*/train_metrics.jsonl": e2e_rows, "run19-*/*/train_metrics.jsonl": e2e_rows, "run20-*/*/train_metrics.jsonl": e2e_rows, "run21-*/*/train_metrics.jsonl": e2e_rows, "run24-*/*/train_metrics.jsonl": e2e_rows, "run26-*/*/train_metrics.jsonl": e2e_rows, "run27-*/*/train_metrics.jsonl": e2e_rows, "run28-*/*/train_metrics.jsonl": e2e_rows, "run29-*/*/train_metrics.jsonl": e2e_rows}
    rows = [row for pattern, parse in parsers.items() for f in sorted(results.glob(pattern)) for row in try_parse(parse, f.parent)]
    df = pd.DataFrame(rows)
    df.to_parquet(results / "metrics.parquet")
    print(df.pivot_table(index=["run", "mode", "c"], columns="metric", values="value").round(1).to_string())


def try_parse(parse, d: Path) -> list[dict]:
    try:
        return parse(d)
    except (FileNotFoundError, IndexError) as e:
        print(f"skipping incomplete {d.name}: {e}")
        return []


def producer_rows(d: Path) -> list[dict]:
    """Server-side prompt tok/s per measured point (from the 1 s Prometheus samples).

    prompt_tok_s is the steady rate while the counter goes from 10% to 90% of the point's tokens. The point window
    also holds ~15 s of client startup (dataset and tokenizer loading), which would bias faster configs down.
    """
    points = pd.read_csv(d / "points.csv")
    rows = []
    for p in points.itertuples():
        m = pd.read_csv(d / p.mode / "metrics.csv")
        w = m[(m.t >= p.t_start) & (m.t <= p.t_end)]
        lo = w.prompt_tokens.iloc[0]
        hi = w.prompt_tokens.iloc[-1]
        s = w[w.prompt_tokens.between(lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo))]
        base = {"run": d.name if d.parent.name == "results" else f"{d.parent.name}/{d.name}", "mode": p.mode, "c": p.c}
        rows += [{**base, "metric": "prompt_tok_s", "value": slope(s.t, s.prompt_tokens)},
                 {**base, "metric": "window_tok_s", "value": slope(w.t, w.prompt_tokens)},
                 {**base, "metric": "wall_s", "value": p.t_end - p.t_start},
                 {**base, "metric": "mean_running", "value": w.running.mean()},
                 {**base, "metric": "mean_waiting", "value": w.waiting.mean()}]
    return rows


def trainer_rows(d: Path) -> list[dict]:
    bench = json.loads((d / "bench.json").read_text())
    base = {"run": d.name, "mode": "synthetic", "c": 0}
    medians = {k.split(".")[1]: v for k, v in flatten(bench["timing"], "timing.").items() if k.endswith(".median")}
    return [{**base, "metric": f"median_{k}", "value": v} for k, v in medians.items()]


def e2e_rows(d: Path) -> list[dict]:
    steps = [json.loads(line) for line in (d / "train_metrics.jsonl").read_text().splitlines()]
    prof = pd.DataFrame([flatten(s["profile"]) | {"step": s["step"], "t": s["t"]} for s in steps if s.get("profile")])
    if prof.empty:
        raise IndexError("no profiled steps (failed run)")
    steady = prof[prof.step >= 5]  # the final entry (end-of-epoch validation) has no profile
    base = {"run": d.name if d.parent.name == "results" else f"{d.parent.name}/{d.name}", "mode": "e2e", "c": 0}
    rows = [{**base, "metric": f"median_{k}", "value": steady[k].median()}
            for k in steady.columns if k.endswith("_ms") or k in ("tokens_per_s", "fetch_frac")]
    wall_s = steady.t.max() - steady.t.min()
    tok_per_step = (steady.tokens_per_s * steady.step_ms / 1000).median()
    rows += [{**base, "metric": "wall_tok_s", "value": tok_per_step * (len(steady) - 1) / wall_s},
             {**base, "metric": "queue_frac", "value": steady.queue_ms.sum() / 1000 / wall_s}]
    # Run 14 shares one server per DP size across trainer runs (vllm-dp3/, vllm-dp1/).
    metrics = next((p for p in (d / "vllm" / "metrics.csv", d.parent / f"vllm-{d.name.split('-')[0]}" / "metrics.csv") if p.exists()), None)
    if metrics is None:  # offline training (run 6) has no producer during training
        return rows
    m = pd.read_csv(metrics)
    w = m[(m.t >= steady.t.min()) & (m.t <= steady.t.max())]
    tok_s = (w.prompt_tokens.iloc[-1] - w.prompt_tokens.iloc[0]) / (w.t.iloc[-1] - w.t.iloc[0])
    rows += [{**base, "metric": "vllm_prompt_tok_s", "value": tok_s},
             {**base, "metric": "vllm_mean_running", "value": w.running.mean()},
             {**base, "metric": "vllm_mean_waiting", "value": w.waiting.mean()}]
    return rows


def slope(t: pd.Series, tokens: pd.Series) -> float:
    return (tokens.iloc[-1] - tokens.iloc[0]) / (t.iloc[-1] - t.iloc[0])


def flatten(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out |= flatten(v, f"{key}.") if isinstance(v, dict) else {key: v}
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
