"""Sample vLLM Prometheus counters every second into a CSV (prompt-token throughput, queue, KV usage)."""

import re
import sys
import time
import urllib.request

METRICS = {
    "prompt_tokens": "vllm:prompt_tokens_total",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
}
ENGINES = ("0", "1")  # per-engine prompt tokens, to check DP load balance


def scrape(url: str) -> dict[str, float]:
    text = urllib.request.urlopen(url, timeout=5).read().decode()
    per_engine = {f"prompt_tokens_e{e}": sum_metric(text, METRICS["prompt_tokens"], e) for e in ENGINES}
    return {k: sum_metric(text, name) for k, name in METRICS.items()} | per_engine


def sum_metric(text: str, name: str, engine: str | None = None) -> float:
    labels = rf"\{{[^}}]*engine=\"{engine}\"[^}}]*\}}" if engine else r"(?:\{[^}]*\})?"
    pattern = rf"^{re.escape(name)}{labels} ([0-9.eE+-]+)$"
    return sum(float(v) for v in re.findall(pattern, text, flags=re.M))


def main(port: str, out_path: str) -> None:
    url = f"http://localhost:{port}/metrics"
    with open(out_path, "w") as f:
        f.write("t," + ",".join([*METRICS, *(f"prompt_tokens_e{e}" for e in ENGINES)]) + "\n")
        while True:
            try:
                row = scrape(url)
                f.write(f"{time.time():.3f}," + ",".join(f"{v:g}" for v in row.values()) + "\n")
                f.flush()
            except OSError:
                pass
            time.sleep(1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
