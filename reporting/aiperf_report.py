"""Report AIPerf SPEED-Bench cells, measured in the steady-state window with validity gates."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import html
import json
import os
from pathlib import Path
import shlex
from statistics import median

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vllm-scripts-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarking.aiperf import gates, read_artifacts, server_stat, server_total, steady_window
from benchmarking.artifacts import write_csv
from reporting.plots import aggregate_concurrency, plot_series, scatter_series, save_figure

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ReportConfig:
    title: str
    subtitle: str
    download_prefix: str
    draft_tokens: int
    public_paths: tuple[tuple[str, str], ...] = ()
    summary_fields: tuple[str, ...] = ()
    instrumentation: str = "none"
    default_capture_note: str = "Default CUDA graph capture sizes: steps with a prefill can exceed them and run eagerly."


def main(config: ReportConfig) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="single run dir (one-tab report)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-csv", type=Path, help="Plot saved run-level mode/concurrency/interactivity/throughput rows")
    parser.add_argument("--series", action="append", help="mode:label:color:marker, repeatable for saved-run plots")
    parser.add_argument("--title", help="Title for saved-run plots")
    parser.add_argument("--svg", action="store_true", help="Saved-run plots: also write an SVG next to the PNG")
    parser.add_argument("--show-medians", action="store_true", help="Saved-run plots: also mark the medians, not only the run dots")
    parser.add_argument("--figsize", nargs=2, type=float, default=(10.5, 4.5), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--mode-suffix", default="", help="run folders are <mode><suffix>, e.g. offcg/oncg with cg")
    parser.add_argument("--run", action="append", default=[],
                        help="slug:label:source[:suffix], repeatable, one tab per run (e.g. default:Default capture sizes:/runs/x)")
    args = parser.parse_args()
    if args.plot_csv:
        with args.plot_csv.open() as stream:
            rows = [dict(r, concurrency=int(r["concurrency"]), interactivity=float(r["interactivity"]),
                         throughput=float(r["throughput"]), cell="main", valid=True) for r in csv.DictReader(stream)]
        series = [tuple(spec.split(":")) for spec in args.series] if args.series else None
        draw(rows, args.output, series=series, title=args.title, figsize=tuple(args.figsize), draft_tokens=config.draft_tokens,
             median_markers=args.show_medians, svg=args.svg)
        return
    runs = [parse_run(spec) for spec in args.run] or [("run", "Results", args.source, args.mode_suffix)]
    args.output.mkdir(parents=True, exist_ok=True)
    panels = [build_run(slug, label, source, suffix, args.output, config) for slug, label, source, suffix in runs]
    render(args.output, panels, config)
    print(args.output / "index.html")


def parse_run(spec: str) -> tuple[str, str, Path, str]:
    slug, label, source, *suffix = spec.split(":")
    return slug, label, Path(source), suffix[0] if suffix else ""


def build_run(slug: str, label: str, source: Path, suffix: str, output: Path, config: ReportConfig) -> dict:
    """Load one run, write its plot and CSVs to output/slug, and return its tab content."""
    paths = sorted(source.glob("*/artifacts/**/profile_export_aiperf.json"))
    paths += sorted(source.glob("*/repeat-*/artifacts*/**/profile_export_aiperf.json"))
    modes = {path.relative_to(source).parts[0].removesuffix(suffix) for path in paths}
    assert paths and "on" in modes, paths
    statuses = sorted(source.glob("worker-gpu*-exit-code.txt"))
    assert statuses and all(s.read_text().strip() == "0" for s in statuses), statuses
    records = [load_run(path, source, suffix=suffix, instrumentation=config.instrumentation) for path in paths]
    rows = sorted((summary(row, config.summary_fields) for row in records), key=lambda row: (row["concurrency"], row["mode"], row["repeat"]))
    assert len({(r["mode"], r["concurrency"]) for r in rows}) == len({r["mode"] for r in rows}) * len(levels(rows))
    (source / "quick-result.json").write_text(json.dumps(records) + "\n")
    out = output / slug
    out.mkdir(parents=True, exist_ok=True)
    draw(rows, out, draft_tokens=config.draft_tokens, svg=True)  # the report embeds the SVG
    write_csv(rows, out / "summary.csv")
    medians = aggregate(rows)
    write_csv(medians, out / "concurrency-summary.csv")
    (out / "summary.json").write_text(json.dumps(medians, indent=2) + "\n")
    return run_panel(slug, label, source, out, rows, suffix, config)


def repeat_index(parts: tuple[str, ...]) -> int:
    """Trial number from an artifact path.

    AIPerf writes `concurrency_8/profile_runs/trial_0002/` for a swept multi-run, the
    older harness wrote `repeat-2/artifacts-c8/`.
    """
    for part in parts:
        for prefix in ("trial_", "run_", "repeat-"):
            if part.startswith(prefix):
                return int(part.removeprefix(prefix))
    return 1


def mode_meta(root: Path, folder: str, parts: tuple[str, ...]) -> Path:
    """Dir holding gpu.txt and server-command.txt: per mode, or per repeat in the old layout."""
    candidates = [root / folder]
    candidates += [root / folder / part for part in parts if part.startswith("repeat-")]
    return next(path for path in candidates if (path / "gpu.txt").exists())


def load_run(path: Path, root: Path, *, suffix: str = "", instrumentation: str = "none") -> dict:
    artifacts = read_artifacts(path)
    data = artifacts.summary
    server = artifacts.server
    metrics = server["metrics"]
    requests = artifacts.requests
    done = artifacts.completed
    lengths = [r["metrics"]["output_sequence_length"]["value"] for r in done]
    phase = next(p for p in data["input_config"]["phases"] if p["name"] == "profiling")
    parts = path.relative_to(root).parts
    folder, mode = parts[0], parts[0].removesuffix(suffix)
    repeat = repeat_index(parts)
    cell = "sentinel" if any(part.endswith("-end") for part in parts) else "main"
    meta = mode_meta(root, folder, parts)
    steady = steady_window(done, phase["concurrency"])
    row = dict(run_id=f"{root.name}/{mode}/{repeat}/{cell}",
               suite=root.name, phase="measurement", mode=mode, cell=cell,
               av_enabled=mode == "on", concurrency=phase["concurrency"], repeat=repeat,
               phase_duration=phase.get("duration"),
               gpu=int((meta / "gpu.txt").read_text()),
               requests_target=phase.get("requests"), requests=len(done), error_rate=data["request_error_rate"]["avg"],
               cancelled=sum(r["metadata"].get("was_cancelled", False) for r in requests),
               duration_s=data["benchmark_duration"]["avg"], aiperf_throughput=data["output_token_throughput"]["avg"],
               acceptance_length=1 + server_total(metrics, "vllm:spec_decode_num_accepted_tokens") / server_total(metrics, "vllm:spec_decode_num_drafts"),
               cap_hit_pct=100 * sum(n >= 1024 for n in lengths) / len(lengths),
               mean_output_tokens=data["output_sequence_length"]["avg"], mean_input_tokens=data["input_sequence_length"]["avg"],
               server_running_p50=server_stat(metrics, "vllm:num_requests_running", "p50"),
               server_waiting_p50=server_stat(metrics, "vllm:num_requests_waiting", "p50"),
               preemptions=server_total(metrics, "vllm:num_preemptions"),
               prompt_set=sha256("\n".join(sorted(r["metadata"]["conversation_id"] for r in requests)).encode()).hexdigest()[:12],
               source_json=str(path.relative_to(root)), dataset="nvidia/SPEED-Bench/throughput_1k",
               benchmark_client="AIPerf 0.13.0", natural_eos=True, output_len=1024,
               prefix_caching=False, temperature=0.0, seed=42,
               commit=(root / "commit.txt").read_text().strip(),
               instrumentation=instrumentation, server_session=f"{mode}/trial-{repeat}",
               server_command=shlex.split((meta / "server-command.txt").read_text()),
               aiperf_summary_json=json.dumps(data), aiperf_server_metrics_json=json.dumps(server),
               aiperf_request_records_json=json.dumps(requests), **steady)
    row.update(gates(row))
    outputs = path.with_name("outputs.json")
    row["aiperf_outputs_json"] = outputs.read_text() if outputs.exists() else None
    return row


def levels(rows: list[dict]) -> list[int]:
    return sorted({r["concurrency"] for r in rows})


def summary(row: dict, extra_fields: tuple[str, ...] = ()) -> dict:
    keys = ["mode", "cell", "concurrency", "repeat", "gpu", "valid", "failed_gates", "requests", "cancelled", "error_rate",
            "duration_s", "window_s", "window_requests", "throughput", "aiperf_throughput", "mean_tpot_ms", "mean_ttft_ms",
            "mean_itl_ms", "acceptance_length", "server_running_p50", "server_waiting_p50", "preemptions",
            "mean_input_tokens", "mean_output_tokens", "cap_hit_pct", "prompt_set", "requests_target", "phase_duration"]
    result = {key: row[key] for key in (*extra_fields, *keys)}
    result["interactivity"] = 1000 / row["mean_tpot_ms"] if row["mean_tpot_ms"] else None
    return result


def measured(rows: list[dict]) -> list[dict]:
    """Main cells that passed every validity gate. Only these enter medians and the plot."""
    return [r for r in rows if r["cell"] == "main" and r["valid"]]


def aggregate(rows: list[dict]) -> list[dict]:
    return [
        {"concurrency": concurrency, "mode": mode, "runs": len(points),
         "cells": sum(r["cell"] == "main" and r["concurrency"] == concurrency and r["mode"] == mode for r in rows),
         **{key: median(row[key] for row in points) for key in
            ("requests", "throughput", "interactivity", "mean_tpot_ms", "mean_ttft_ms", "mean_itl_ms", "acceptance_length")}}
        for concurrency in levels(rows) for mode in ("off", "on")
        if (points := [r for r in measured(rows) if r["concurrency"] == concurrency and r["mode"] == mode])
    ]


def draw(rows: list[dict], output: Path, *, series: list[tuple[str, str, str, str]] | None = None,
         title: str | None = None, figsize: tuple[float, float] = (10.5, 4.5), draft_tokens: int = 7,
         median_markers: bool = False, svg: bool = False, linestyles: dict[str, str] | None = None) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    valid = measured(rows)
    medians = aggregate(rows) if series is None else []
    styles = series or [("off", f"Median · AV off · k={draft_tokens}", "#d97706", "o"), ("on", f"Median · AV on · k={draft_tokens}", "#08916d", "D")]
    for mode, label, color, marker in styles:
        runs = [r for r in valid if r["mode"] == mode]
        scatter_series(ax, runs, "interactivity", "throughput", color=color, marker=marker, alpha=0.4, s=42)
        grouped = aggregate_concurrency(runs, ["interactivity", "throughput"]) if series else [r for r in medians if r["mode"] == mode]
        plot_series(ax, grouped, "interactivity", "throughput", color=color, marker=marker if median_markers else "",
                    linewidth=2, linestyle=(linestyles or {}).get(mode, "-"), label=label)
        if series:
            for row in grouped:
                ax.annotate(f"c{row['concurrency']}", (row["interactivity"], row["throughput"]),
                            xytext=(7, 8), textcoords="offset points", fontsize=8, color=color)
    for row in medians:
        ax.annotate(f"c{row['concurrency']}", (row["interactivity"], row["throughput"]), xytext=(7, 8), textcoords="offset points", fontsize=9)
    ax.set(xlabel="Interactivity: 1 / mean request TPOT (tok/s/user)", ylabel="Steady-state output throughput (tok/s)", xlim=(0, max(r["interactivity"] for r in valid) * 1.16), ylim=(0, max(r["throughput"] for r in valid) * 1.18))
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    if title:
        ax.set_title(title)
    save_figure(fig, output / "throughput-interactivity", svg=svg)


METRICS = [("throughput", "Output tok/s"), ("interactivity", "Tok/s/user"), ("mean_tpot_ms", "TPOT ms"),
           ("mean_ttft_ms", "TTFT mean ms"), ("mean_itl_ms", "ITL mean ms"), ("acceptance_length", "AL"),
           ("requests", "Requests / run")]


def render(output: Path, panels: list[dict], config: ReportConfig) -> None:
    """One page, one top-level tab per run (no tab bar when there is a single run)."""
    theme = (REPO / "reporting/b200-theme.css").read_text()
    rules = [rule for p in panels for rule in p["rules"]] + [
        rule for p in panels for rule in tab_rules(f"run-{p['slug']}", "run-tabs", f".run-panels>#panel-run-{p['slug']}")]
    choices = "".join(f'<input class="metric-choice" type="radio" name="run" id="run-{p["slug"]}" {"checked" if i == 0 else ""}>'
                      for i, p in enumerate(panels))
    labels = "".join(f'<label for="run-{p["slug"]}">{html.escape(p["label"])}</label>' for p in panels)
    bodies = "".join(f'<div class="tab-panel run-panel" id="panel-run-{p["slug"]}">{p["html"]}</div>' for p in panels)
    tabs = f'{choices}<div class="metric-tabs run-tabs">{labels}</div><div class="run-panels">{bodies}</div>' if len(panels) > 1 else panels[0]["html"]
    first = panels[0]["source"]
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(config.title)}</title><style>{theme}
pre {{ overflow-x: auto; font-size: 12px; padding: 16px; background: #eef2f7; }}
.run-tabs {{ margin-bottom: 8px; }}
.run-panel {{ display: none; }}
{chr(10).join(rules)}
.comparison-table th.av-off,.comparison-table td.av-off {{ background: #fff4e5; font-weight: 650; }}
.comparison-table th.av-on,.comparison-table td.av-on {{ background: #e7f6f0; font-weight: 650; }}
.comparison-table th.delta,.comparison-table td.delta {{ background: #e9efff; color: #1746a2; font-weight: 750; }}
</style></head><body><h1>{html.escape(config.title)}</h1>
<p class="subtitle">{html.escape(config.subtitle)}</p>
<p>Each cell sends a fixed number of requests at fixed concurrency and waits for all of them to finish (trailing c1 is a drift sentinel). Two workers on two GPUs alternate AV off and on per repeat with a fresh server each time, so both modes run on both GPUs. Throughput counts output tokens that arrive in the steady-state window: from the c-th completion until the last request is issued. TPOT, ITL and TTFT are means over requests that start inside that window (ITL over all their chunk gaps). Commit <code>{records_commit(first)}</code>.</p>
{tabs}
<footer><p>Native AIPerf SPEED-Bench loader, unchanged resolved throughput-1K dataset, seeded shuffle (42), so every cell uses a prefix of the same prompt order and AV off and on see identical prompts. Natural EOS, maximum 1,024 output tokens, temperature 0, thinking disabled. Prefix caching disabled. Gates: all requests completed and none cancelled, no errors, no preemptions, server running p50 ≥ 0.9·c, server waiting p50 = 0, window ≥ 5 s. AL uses accepted-token and draft-step totals from AIPerf's server-metric exports.</p></footer>
<details><summary>Benchmark config</summary><pre>{html.escape(public((first / "steady-speedbench.yaml").read_text(), config.public_paths))}</pre><pre>aiperf profile --config steady-speedbench.yaml  # __C__, __N__ from the cell list</pre></details></body></html>'''
    (output / "index.html").write_text(page)


def run_panel(slug: str, label: str, source: Path, out: Path, rows: list[dict], suffix: str, config: ReportConfig) -> dict:
    """Tab content for one run: capture setting, plot, metric tables and server commands. Links point into slug/."""
    svg = (out / "throughput-interactivity.svg").read_text()
    svg = svg[svg.index("<svg"):]
    medians = aggregate(rows)
    choices, labels, panels, rules = [], [], [], []
    for index, (key, name) in enumerate(METRICS):
        tab = f"{slug}-metric-{key}"
        choices.append(f'<input class="metric-choice" type="radio" name="{slug}-table" id="{tab}" {"checked" if index == 0 else ""}>')
        labels.append(f'<label for="{tab}">{name}</label>')
        rules.extend(tab_rules(tab, "metric-tabs", f".panels>#panel-{tab}"))
        body = [comparison_row(concurrency, key, medians, rows) for concurrency in levels(rows)]
        panels.append(f'<section class="tab-panel" id="panel-{tab}"><div class="table-scroll"><table class="comparison-table"><thead><tr><th>Concurrency</th><th>Valid runs off / on</th><th class="av-off">AV off</th><th class="av-on">AV on</th><th class="delta">Δ on − off</th><th class="delta">Δ %</th></tr></thead><tbody>{"".join(body)}</tbody></table></div></section>')
    tables = "".join(choices) + f'<div class="metric-tabs">{"".join(labels)}</div><div class="panels">{"".join(panels)}</div>'
    modes = sorted({r["mode"] for r in rows})
    commands = {mode: public((source / f"{mode}{suffix}" / "server-command.txt").read_text(), config.public_paths) for mode in modes}
    shown = "".join(f"<h2>AV {mode}</h2><pre>{html.escape(cmd)}</pre>" for mode, cmd in commands.items())
    count = sum(r["cell"] == "main" for r in rows)
    valid = len(measured(rows))
    body = f'''<p><strong>{capture_note(commands[modes[0]], config.default_capture_note)}</strong> {valid} of {count} measurement cells passed all validity gates ({workload_note(rows)}, measured {run_date(source)}).</p>
<section class="card"><figure>{svg}<figcaption>Faint points show individual valid runs. Lines connect medians. Interactivity = 1000 / mean request TPOT in milliseconds.<br><strong>Download figure:</strong> <a href="{slug}/throughput-interactivity.png" download="{config.download_prefix}-{slug}-throughput-interactivity.png">PNG</a> · <a href="{slug}/throughput-interactivity.svg" download="{config.download_prefix}-{slug}-throughput-interactivity.svg">SVG</a></figcaption></figure></section>
<section class="card"><h2>Metrics</h2>{tables}<p class="metric-note">Values are medians across valid runs. Δ is AV on minus AV off, and Δ% is relative to AV off. <a href="{slug}/concurrency-summary.csv">Median CSV</a> · <a href="{slug}/summary.csv">Run-level CSV</a> · <a href="{slug}/summary.json">Median JSON</a> · <a href="{slug}/throughput-interactivity.svg">SVG</a> · <a href="{slug}/throughput-interactivity.png">PNG</a></p></section>
<details><summary>Server commands</summary>{shown}</details>'''
    return dict(slug=slug, label=label, source=source, html=body, rules=rules)


def workload_note(rows: list[dict]) -> str:
    """Describe the sweep from the loaded runs, so no side file has to track the yaml."""
    concurrencies = sorted({row["concurrency"] for row in rows})
    trials = len({row["repeat"] for row in rows})
    duration = rows[0].get("phase_duration")
    shape = f"{duration:g}s cells" if duration else f"{rows[0]['requests_target']} requests"
    return f"c={','.join(map(str, concurrencies))}, {shape}, {trials} trials"


def run_date(source: Path) -> str:
    """Run dirs may end in YYYYMMDD, otherwise use when the run checked out its commit."""
    stamp = source.name.rsplit("-", 1)[-1]
    if len(stamp) == 8 and stamp.isdigit():
        return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"
    return datetime.fromtimestamp((source / "commit.txt").stat().st_mtime).strftime("%Y-%m-%d")


def capture_note(command: str, default_note: str) -> str:
    """Describe the CUDA graph capture list from the server command."""
    if "cudagraph_capture_sizes" not in command:
        return default_note
    sizes = [int(s) for s in command.split("cudagraph_capture_sizes")[1].split("[")[1].split("]")[0].replace("\\", "").split(",")]
    extra = [s for s in sizes if s > 1024]
    return (f"Extended CUDA graph capture sizes: the default list plus {len(extra)} sizes from {extra[0]:,} to {extra[-1]:,} tokens, "
            "so steps with a prefill run with piecewise graphs.")


def tab_rules(tab: str, bar: str, panel: str) -> list[str]:
    return [f'#{tab}:checked~.{bar} label[for="{tab}"]{{background:#235cca;color:white}}',
            f'#{tab}:checked~{panel}{{display:block}}',
            f'#{tab}:focus-visible~.{bar} label[for="{tab}"]{{outline:3px solid #e4ad31;outline-offset:3px}}']


def comparison_row(concurrency: int, key: str, medians: list[dict], rows: list[dict]) -> str:
    points = {r["mode"]: r for r in medians if r["concurrency"] == concurrency}
    cells = {m: sum(r["cell"] == "main" and r["concurrency"] == concurrency and r["mode"] == m for r in rows) for m in ("off", "on")}
    runs = " / ".join(f'{points[m]["runs"] if m in points else 0}/{cells[m]}' for m in ("off", "on"))
    if len(points) < 2:
        return f'<tr><th scope="row">{concurrency}</th><td>{runs}</td><td colspan="4">no valid runs in at least one mode</td></tr>'
    off, on = points["off"][key], points["on"][key]
    delta = on - off
    percent = "N/A" if off == 0 else f"{100 * delta / off:+.2f}%"
    return f'<tr><th scope="row">{concurrency}</th><td>{runs}</td><td class="av-off">{off:,.2f}</td><td class="av-on">{on:,.2f}</td><td class="delta">{delta:+,.2f}</td><td class="delta">{percent}</td></tr>'


def records_commit(source: Path) -> str:
    return (source / "commit.txt").read_text().strip()


def public(text: str, paths: tuple[tuple[str, str], ...]) -> str:
    """Replace configured machine-local paths in reproduction commands."""
    for local, portable in paths:
        text = text.replace(local, portable)
    return text
