"""Render a benchmark summary.json as markdown tables (written next to it as tables.md).

Usage: python -m server.evals.card_caching.report server/evals/card_caching/results/offline
"""

import json
import sys
from pathlib import Path

WORKLOADS = ["cold", "warm", "update_1pct", "update_5pct", "update_10pct", "archived_followup", "lifecycle_busy"]


def fmt(ms: float) -> str:
    return f"{ms:,.1f}" if ms < 100 else f"{ms:,.0f}"


def render(summary: dict) -> str:
    runs = summary["runs"]
    out = [f"Encoder: {summary['encoder']}", ""]

    configs = summary.get("configs", "A = embedding cache only, B = + card cache")  # older summaries lack it
    out += [f"## Retrieval latency, median ms (P95 in brackets): {configs}", ""]
    out.append("| Agents × entries | Logs on disk | Workload | A | B | Speed-up |")
    out.append("|---|---|---|---|---|---|")
    for run in runs:
        for w in WORKLOADS:
            if w not in run["workloads"]:
                continue
            a, b = run["workloads"][w]["A"], run["workloads"][w]["B"]
            out.append(f"| {run['agents']:,} × {run['entries']} | {run['disk_mb']:,.0f} MB | {w} | "
                       f"{fmt(a['latency_median_ms'])} ({fmt(a['latency_p95_ms'])}) | "
                       f"{fmt(b['latency_median_ms'])} ({fmt(b['latency_p95_ms'])}) | "
                       f"{a['latency_median_ms'] / b['latency_median_ms']:.1f}× |")

    out += ["", "## Work per request in B (the last column is A)", ""]
    out.append("| Agents × entries | Workload | Cards built | Rebuilt | Hit rate | Log reads | Memory reads | Embeddings | A: log reads |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        for w in WORKLOADS:
            if w not in run["workloads"]:
                continue
            a, b = run["workloads"][w]["A"], run["workloads"][w]["B"]
            out.append(f"| {run['agents']:,} × {run['entries']} | {w} | {run['agents']:,} | {b['rebuilds_per_request']:,.0f} | "
                       f"{b['cache_hit_rate']:.1%} | {b['log_reads_per_request']:,.0f} | {b['memory_reads_per_request']:,.0f} | "
                       f"{b['embeddings_per_request']:,.0f} | {a['log_reads_per_request']:,.0f} |")

    out += ["", "## Memory (tracemalloc, MB)", ""]
    out.append("| Agents × entries | Cold peak A | Cold peak B | Warm peak A | Warm peak B | Retained A | Retained B | Extra retained by B | Per agent |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        a, b = run["memory"]
        extra = b["retained_mb"] - a["retained_mb"]
        out.append(f"| {run['agents']:,} × {run['entries']} | {a['cold_peak_mb']:.2f} | {b['cold_peak_mb']:.2f} | "
                   f"{a['warm_peak_mb']:.2f} | {b['warm_peak_mb']:.2f} | {a['retained_mb']:.2f} | {b['retained_mb']:.2f} | "
                   f"{extra:.2f} | {extra * 1e6 / run['agents'] / 1e3:.2f} KB |")

    out += ["", "## Correctness: A vs B on identical requests", ""]
    out.append("| Agents × entries | Requests | Same selected agents | Same cards | Max score difference | Target found A / B |")
    out.append("|---|---|---|---|---|---|")
    for run in runs:
        ws = run["workloads"].values()
        requests = sum(w["A"]["requests"] for w in ws)
        found_a = sum(w["A"]["target_found_rate"] * w["A"]["requests"] for w in ws)
        found_b = sum(w["B"]["target_found_rate"] * w["B"]["requests"] for w in ws)
        out.append(f"| {run['agents']:,} × {run['entries']} | {requests} | {all(w['identical_selection'] for w in ws)} | "
                   f"{all(w['identical_cards'] for w in ws)} | {max(w['max_score_diff'] for w in ws):.1e} | "
                   f"{found_a:.0f} / {found_b:.0f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    text = render(json.loads((folder / "summary.json").read_text()))
    (folder / "tables.md").write_text(text, encoding="utf-8")
    print(text)
