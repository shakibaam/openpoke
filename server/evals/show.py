"""Print the saved evaluation results as terminal tables (read-only: no LLM calls, no reruns, no writes).

Every number is read from the saved result files listed in SOURCES; nothing is recomputed from scratch
except simple derived values (counts from rates, before -> after changes, memory saved per archived agent).

Run from the repository root:
    python -m server.evals.show                 # everything
    python -m server.evals.show e2e calibration # one or more evaluations
    python -m server.evals.show performance     # the three performance benchmarks
    python -m server.evals.show --list          # names and the files they read
"""

from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable, Dict, List, Sequence

EVALS = Path(__file__).resolve().parent
LIFECYCLE = EVALS / "lifecycle" / "results"
SOURCES = {
    "summarization": [EVALS / "summarization" / "results" / "20261209-162701" / "metrics.json",
                      EVALS / "summarization" / "scenarios.json"],
    "simulation": [LIFECYCLE / "lifecycle" / "lifecycle_metrics.json"],
    "calibration": [LIFECYCLE / "calibration" / "threshold_calibration.json"],
    "e2e": [LIFECYCLE / "e2e-20261209-183547" / "metrics.json", LIFECYCLE / "e2e-20261209-183547" / "predictions.jsonl"],
    "history-caching": [LIFECYCLE / "history_caching" / "summary.json", LIFECYCLE / "history_caching_minilm" / "summary.json"],
    "roster-index": [LIFECYCLE / "roster_index" / "summary.json"],
    "offloading": [LIFECYCLE / "offloading" / "summary.json", LIFECYCLE / "offloading" / "rerun_5000x40.json"],
}
GROUPS = {"performance": ["history-caching", "roster-index", "offloading"]}


# ---------------------------------------------------------------- helpers

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers: Sequence[str], rows: List[Sequence[object]], align: str = "") -> str:
    """Box-free aligned table; align is one char per column (l or r), default: first left, rest right."""
    cells = [[str(c) for c in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    align = align or "l" + "r" * (len(headers) - 1)
    fmt = lambda r: "  ".join(c.ljust(w) if a == "l" else c.rjust(w) for c, w, a in zip(r, widths, align))  # noqa: E731
    return "\n".join([fmt(cells[0]), "  ".join("-" * w for w in widths), *map(fmt, cells[1:])])


def title(text: str, source: Sequence[Path]) -> None:
    print(f"\n{'=' * 100}\n{text}")
    print("source: " + ", ".join(str(p.relative_to(EVALS.parent.parent)) for p in source))
    print("=" * 100)


def pct(v, digits: int = 1) -> str:
    return "n/a" if v is None else f"{v * 100:.{digits}f}%"


def change(before: float, after: float) -> str:
    return "n/a" if not before else f"{(after - before) / before * 100:+.1f}%"


def ms(v: float) -> str:
    return f"{v:,.1f}" if v < 100 else f"{v:,.0f}"


def ms_pair(before: float, after: float) -> str:
    """before → after in ms, both with the precision of the larger value (as in RESULTS.md: 901 → 54)."""
    digits = 1 if max(before, after) < 100 else 0
    return f"{before:,.{digits}f} → {after:,.{digits}f}"


def whole(v: float) -> str:
    """Thousands separator, rounding halves up (28,702.5 -> 28,703, as reported), not to even."""
    return f"{int(Decimal(str(v)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"


# ---------------------------------------------------------------- evaluations

def show_summarization() -> None:
    metrics_path, scenarios_path = SOURCES["summarization"]
    m = load(metrics_path)
    facts = sum(len(s["facts"]) for s in load(scenarios_path))
    b, p = m["baseline"], m["proposed"]
    title("History summarization (real LLM): baseline = full history, proposed = incremental summary", SOURCES["summarization"])
    rows = [
        (f"Fact preservation ({facts} facts)", pct(b["overall"]["fact_retention"]), pct(p["overall"]["fact_retention"]), ""),
        (f"Question-answering accuracy ({p['overall']['questions']} questions)", pct(b["overall"]["accuracy"]),
         pct(p["overall"]["accuracy"]), ""),
        ("Correct 'UNKNOWN' on unanswerable questions", pct(b["unanswerable"]["correct_abstention_rate"]),
         pct(p["unanswerable"]["correct_abstention_rate"]), ""),
        ("History size in the prompt (mean characters)", f"{b['history_chars_mean']:,}", f"{p['history_chars_mean']:,}",
         change(b["history_chars_mean"], p["history_chars_mean"])),
        ("Input tokens per question (mean)", f"{b['questions']['input_tokens_mean']:,}", f"{p['questions']['input_tokens_mean']:,}",
         change(b["questions"]["input_tokens_mean"], p["questions"]["input_tokens_mean"])),
        ("Summarization LLM calls", b["summarization"]["calls"], p["summarization"]["calls"], ""),
        ("Cost: questions", f"${b['questions']['cost_usd']:.2f}", f"${p['questions']['cost_usd']:.2f}", ""),
        ("Cost: summarization", f"${b['summarization']['cost_usd']:.2f}", f"${p['summarization']['cost_usd']:.2f}", ""),
        ("Total LLM cost, incl. summarization", f"${b['total_cost_usd']:.2f}", f"${p['total_cost_usd']:.2f}",
         change(b["total_cost_usd"], p["total_cost_usd"])),
        ("API errors", b["overall"]["api_errors"], p["overall"]["api_errors"], ""),
    ]
    print(table(["Metric", "Baseline", "Proposed", "Change"], rows))
    print(f"\nModel: {m['run']['execution_agent_model']} · summarize {m['run']['execution_summary_threshold']} entries, "
          f"keep {m['run']['execution_summary_tail_size']} raw")


def show_simulation() -> None:
    m = load(SOURCES["simulation"][0])
    w, r = m["workload"], m["results"]
    title(f"Lifecycle simulation (deterministic, no LLM): {w['agents']} creations + follow-ups = {w['operations']} operations",
          SOURCES["simulation"])
    labels = {k: ("No limit" if v["capacity"] == "unlimited" else f"MAX_ACTIVE_AGENTS={v['capacity']}") for k, v in r.items()}
    checkpoints = list(next(iter(r.values()))["active_by_agents_created"])
    print(table(["Active agents after N creations", *checkpoints],
                [(labels[k], *v["active_by_agents_created"].values()) for k, v in r.items()]))
    print()
    rows = [("Final active agents", *(v["final_active"] for v in r.values())),
            ("Final archived agents", *(v["final_archived"] for v in r.values())),
            ("Follow-ups", *(v["reuses"] for v in r.values())),
            ("Reactivations (successful / total)", *(f"{v['reactivations_successful']}/{v['reactivations']}" for v in r.values())),
            ("History kept on reactivation", *(f"{v['reactivated_history_preserved']}/{v['reactivations']}" for v in r.values())),
            ("History preserved, all agents", *(v["history_preserved_all_agents"] for v in r.values()))]
    print(table(["Metric", *labels.values()], rows))
    unlimited, capped = r["unlimited"]["final_active"], min(v["final_active"] for v in r.values())
    print(f"\nActive agents: {unlimited} → {capped} ({(1 - capped / unlimited) * 100:.0f}% fewer)")


def show_calibration() -> None:
    m = load(SOURCES["calibration"][0])
    pooled = m["pooled"]
    p = pooled[0]
    title("Threshold calibration (MiniLM, no LLM)", SOURCES["calibration"])
    print(f"{p['reuse_cases'] + p['new_cases'] + p['other_cases']} case instances (rosters of {' and '.join(map(str, m['sizes']))} agents): "
          f"Recall@{m['top_k']} on the {p['reuse_cases']} that need an existing agent; {p['new_cases']} 'new' cases.\n"
          f"Selection rule: {m['selection_rule']}\n")
    rows = []
    for t in pooled:
        label = f"none (top-{m['top_k']})" if t["threshold"] is None else f"{t['threshold']:.2f}"
        if t["threshold"] == m["chosen_threshold"]:
            label += "  <- chosen"
        rows.append((label, f"{t['recall_at_5']:.3f}", t["cases_missing_a_relevant_agent"], f"{t['shown_mean']:.2f}",
                     f"{t['irrelevant_shown_mean']:.2f}", pct(t["new_cases_empty_rate"], 0)))
    print(table(["Threshold", "Recall@5", "Cases missing", "Shown/case", "Irrelevant/case", "Empty on new"], rows))
    d = m["score_distribution"]
    print(f"\nRelevant agent's best score: min {d['gold_best_score']['min']}, median {d['gold_best_score']['median']} · "
          f"best irrelevant score on 'new' cases: median {d['new_case_top_score']['median']}, max {d['new_case_top_score']['max']}")


def show_e2e() -> None:
    metrics_path, predictions_path = SOURCES["e2e"]
    m = load(metrics_path)
    res, run = m["results"], m["run"]
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    configs = list(res)
    names = {"A": "A baseline", "D": "D dense top-5", "E": "E proposed"}
    first = configs[0]
    by_type = {t: sum(1 for p in predictions if p["config"] == first and p["type"] == t) for t in res[first]["accuracy_by_type"]}
    title(f"End-to-end routing (real LLM, {run['model']}): {res[first]['scenarios']} scenarios per configuration, "
          f"execution mocked", SOURCES["e2e"])

    def row(label: str, get: Callable[[dict], object]) -> tuple:
        return (label, *(get(res[c]) for c in configs))

    def rate_count(key: str, n: int) -> Callable[[dict], str]:
        return lambda r: "n/a" if r[key] is None else f"{pct(r[key])} ({round(r[key] * n)}/{n})"

    n = res[first]["scenarios"]
    rows = [
        row("Routing accuracy", rate_count("routing_accuracy", n)),
        row(f"Correct reuse of older agents ({by_type['reactivate']} scenarios)", rate_count("correct_dormant_or_archived_rate", by_type["reactivate"])),
        row("Reactivation success (E)", rate_count("reactivation_success", by_type["reactivate"])),
        row(f"Correct reuse of an active agent ({by_type['reuse_active'] + by_type['similar_distinct']})",
            lambda r: pct(r["correct_reuse_rate"])),
        row(f"Correct new agent ({by_type['new']})", lambda r: pct(r["new_agent_correct_rate"])),
        row("Redundant agent creation", lambda r: pct(r["redundant_creation_rate"])),
        row("Agents shown per request", lambda r: f"{r['shown_agents_mean']:g}"),
        row("Agent information shown (characters)", lambda r: whole(r['active_agents_chars_mean'])),
        row("Active agents (mean / max)", lambda r: f"{r['mean_active_after']:g} / {r['max_active_after']}"),
        row("First-call input tokens (mean)", lambda r: whole(r['first_call_input_tokens_mean'])),
        row("Input tokens per scenario (mean)", lambda r: whole(r['input_tokens_mean'])),
        row("Output tokens per scenario (mean)", lambda r: whole(r['output_tokens_mean'])),
        row("LLM calls per scenario", lambda r: f"{r['llm_calls_mean']:g}"),
        row("LLM latency per scenario", lambda r: f"{r['llm_latency_s_mean']:g} s"),
        row(f"Cost ({n} scenarios)", lambda r: f"${r['cost_usd']:.2f}"),
        row("API errors", lambda r: r["api_errors"]),
    ]
    print(table(["Metric", *(names.get(c, c) for c in configs)], rows))
    print()
    print(table(["Accuracy by scenario type", *(names.get(c, c) for c in configs)],
                [(f"{t} ({by_type[t]})", *(pct(res[c]["accuracy_by_type"][t], 0) for c in configs)) for t in by_type]))
    wrong = [p for p in predictions if p["outcome"] != "correct"]
    for p in wrong:
        print(f"\nIncorrect: {p['config']} {p['case_id']} ({p['outcome']}): {p['request']}"[:200])
        expected = " or ".join("+".join(a for group in option for a in group) for option in p["decisions"])
        print(f"  expected: {expected} · routed to: {', '.join(p['targets']) or 'nothing'}")
    print(f"\nTotal cost of the run: ${run['total_cost_usd']:.2f} · external action attempts: {run['external_action_attempts']}")


def _workload_table(summary: dict, workload: str = "warm") -> str:
    rows = []
    for r in summary["runs"]:
        a, b = r["workloads"][workload]["A"], r["workloads"][workload]["B"]
        identical = all(w["identical_selection"] and w["identical_cards"] and w["max_score_diff"] == 0
                        for w in r["workloads"].values())
        rows.append((f"{r['agents']:,} × {r['entries']}", ms_pair(a["latency_median_ms"], b["latency_median_ms"]),
                     f"{a['latency_median_ms'] / b['latency_median_ms']:.1f}×", "yes" if identical else "NO"))
    return table(["Agents × log entries", "A → B (ms)", "Speed-up", "Identical results (all workloads)"], rows)


def show_history_caching() -> None:
    offline, minilm = SOURCES["history-caching"]
    s = load(offline)
    title("Performance 1: history caching (synthetic, no LLM)", SOURCES["history-caching"])
    print(f"{s.get('configs', 'A = no card history cache, B = card history cache')}\nWarm request, median latency, encoder {s['encoder']}:\n")
    print(_workload_table(s))
    if minilm.exists():
        v = load(minilm)
        print(f"\nValidation with the real encoder ({v['encoder']}), warm request:\n")
        print(_workload_table(v))
    print("\nAll workloads (cold, updates, archived, busy): python -m server.evals.lifecycle.benchmark report <folder>")


def show_roster_index() -> None:
    s = load(SOURCES["roster-index"][0])
    title("Performance 2: roster indexing (synthetic, no LLM)", SOURCES["roster-index"])
    print(f"{s['configs']}\nWarm request, median latency, encoder {s['encoder']}:\n")
    print(_workload_table(s))


def show_offloading() -> None:
    main_path, rerun_path = SOURCES["offloading"]
    runs, reruns = load(main_path), {(r["agents"], r["entries"]): r for r in load(rerun_path)}
    title("Performance 3: memory offloading (synthetic, no LLM): archive all but 20, retrieve, reactivate 5",
          SOURCES["offloading"])
    rows = []
    for r in runs:
        b, a = r["before"], r["after"]
        mb_b, mb_a = b["memory_mb"]["after_retrieval"], a["memory_mb"]["after_retrieval"]
        archived = a["objects"]["after_archiving"]["archived_records"]
        rerun = reruns.get((r["agents"], r["entries"]))
        steady = rerun or r
        latency = ms_pair(steady["before"]["steady"]["median_ms"], steady["after"]["steady"]["median_ms"]) + ("*" if rerun else "")
        rows.append((f"{r['agents']:,} × {r['entries']}", f"{mb_b:.2f} → {mb_a:.2f} MB",
                     f"{(mb_b - mb_a) * 1e3 / archived:.1f} KB", latency,
                     f"{b['steady']['reads_per_request']:g} → {a['steady']['reads_per_request']:g}",
                     "yes" if r["identical_selection"] and r["identical_cards"] and r["max_score_diff"] == 0 else "NO",
                     "yes" if a["history_preserved"] else "NO"))
    print(table(["Agents × entries", "Retained memory", "Saved/archived agent", "Steady latency (ms)",
                 "Files read/request", "Identical results", "History preserved"], rows))
    for (n, e), rerun in reruns.items():
        main = next(r for r in runs if (r["agents"], r["entries"]) == (n, e))
        print(f"\n* {n:,} × {e}: latency from the clean rerun ({rerun_path.name}); the main run was under load "
              f"({ms_pair(main['before']['steady']['median_ms'], main['after']['steady']['median_ms'])} ms).")
    a = runs[-1]["after"]["objects"]["after_retrieval"]
    b = runs[-1]["before"]["objects"]["after_retrieval"]
    print(f"In memory at {runs[-1]['agents']:,} agents after retrieval (before → after): cached histories "
          f"{b['history_cache']} → {a['history_cache']}, working memories {b['working_memories']} → "
          f"{a['working_memories']}, embeddings {b['embeddings']} → {a['embeddings']}")


SHOW = {"summarization": show_summarization, "simulation": show_simulation, "calibration": show_calibration,
        "e2e": show_e2e, "history-caching": show_history_caching, "roster-index": show_roster_index,
        "offloading": show_offloading}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="name",
                        help=f"one or more of: {', '.join([*SHOW, *GROUPS, 'all'])} (default: all)")
    parser.add_argument("--list", action="store_true", help="list the evaluations and the files they read")
    args = parser.parse_args()
    if args.list:
        for name, paths in SOURCES.items():
            print(f"{name:<16} " + ", ".join(str(p.relative_to(EVALS.parent.parent)) for p in paths))
        print(f"{'performance':<16} = {', '.join(GROUPS['performance'])}")
        return
    unknown = [n for n in args.names if n not in [*SHOW, *GROUPS, "all"]]
    if unknown:
        parser.error(f"unknown evaluation {', '.join(unknown)}; choose from {', '.join([*SHOW, *GROUPS, 'all'])}")
    selected: List[str] = []
    for name in args.names or ["all"]:
        for item in (list(SHOW) if name == "all" else GROUPS.get(name, [name])):
            if item not in selected:
                selected.append(item)
    for name in selected:
        SHOW[name]()
    print()


if __name__ == "__main__":
    main()
