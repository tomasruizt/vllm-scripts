"""AL of each run vs the first (paired bootstrap over requests), overall and
split by whether the round follows a rejection (only those rounds get carry).
  python al_compare.py results/<base> results/<run> ...
A carry_log row is a request's draft step: the first row of a request follows
prefill, every later row follows a verification of 15 drafts. The first draft after
prefill (row 2) counts in "all" only: no verification precedes it."""

import json
import sys

import duckdb
import numpy as np
import pandas as pd

K = 15
BOOT = 2000


def main(run_dirs: list[str]) -> None:
    tables = {d.rstrip("/").split("/")[-1]: per_request(d) for d in run_dirs}
    names = list(tables)
    base = tables[names[0]]
    for name in names:
        print(name, summarize(tables[name], base))


def per_request(run_dir: str):
    """Accepted drafts and rounds per request, by the previous round's outcome."""
    log = last_execution(f"{run_dir}/carry_log.jsonl")  # noqa: F841 (read by duckdb)
    q = f"""
    with rows as (
      select split_part(req_id, '-', 1) as req_id, num_rejected,
        row_number() over (partition by split_part(req_id, '-', 1) order by pending_pos) as i,
        lag(num_rejected) over (partition by split_part(req_id, '-', 1) order by pending_pos) as prev
      from log
    )
    select req_id,
      sum({K} - num_rejected) as acc, count(*) as rounds,
      sum(case when prev > 0 and i > 2 then {K} - num_rejected end) as acc_after_rej,
      count(case when prev > 0 and i > 2 then 1 end) as rounds_after_rej,
      sum(case when prev = 0 and i > 2 then {K} - num_rejected end) as acc_after_full,
      count(case when prev = 0 and i > 2 then 1 end) as rounds_after_full
    from rows where i > 1 group by req_id order by req_id
    """
    return duckdb.sql(q).df().set_index("req_id").fillna(0)


def last_execution(path: str) -> pd.DataFrame:
    """Rows of real requests from the last execution in the log. The logger appends,
    and each execution starts with engine warmup requests (ids starting with '_')."""
    rows = [json.loads(line) for line in open(path)]
    warmup = [r["req_id"].startswith("_") for r in rows]
    starts = [i for i, w in enumerate(warmup) if w and (i == 0 or not warmup[i - 1])]
    last = rows[starts[-1] if starts else 0 :]
    cols = ["req_id", "pending_pos", "num_rejected"]
    return pd.DataFrame([{c: r[c] for c in cols} for r in last if not r["req_id"].startswith("_")])


def summarize(run, base) -> str:
    common = run.index.intersection(base.index)
    run = run.loc[common]
    base = base.loc[common]
    parts = []
    for suffix in ("", "_after_rej", "_after_full"):
        acc = run[f"acc{suffix}"].to_numpy()
        rounds = run[f"rounds{suffix}"].to_numpy()
        al = 1 + acc.sum() / rounds.sum()
        lo, hi = paired_ci(run, base, suffix)
        label = suffix.lstrip("_") or "all"
        parts.append(f"{label}: AL={al:.2f} d={lo:+.2f}..{hi:+.2f}")
    return f"n={len(common)} " + " | ".join(parts)


def paired_ci(run, base, suffix: str) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(run), (BOOT, len(run)))
    diffs = al(run, suffix, idx) - al(base, suffix, idx)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def al(table, suffix: str, idx: np.ndarray) -> np.ndarray:
    acc = table[f"acc{suffix}"].to_numpy()[idx].sum(1)
    rounds = table[f"rounds{suffix}"].to_numpy()[idx].sum(1)
    return 1 + acc / rounds


if __name__ == "__main__":
    main(sys.argv[1:])
