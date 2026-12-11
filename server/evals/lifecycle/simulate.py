"""Evaluation 1 (offline, no LLM): does the active agent population stay bounded as agents are created?

Workload (identical for both configurations, seeded, from an empty folder):
  - The routing dataset's 200 agents are created one per simulated minute, in their creation order,
    with their real names, descriptions and first task. Each gets a working-memory summary.
  - After every 5th creation, one earlier agent (picked at random, seed 7) gets a follow-up task:
    40 reuses, 240 operations in total. Under a capacity limit most of them hit archived agents.

Every operation goes through the real send_message_to_agent (roster, capacity check, LRU archiving,
reactivation). Only the execution is faked: it writes a response to the log, like a finished task.

Configurations: unlimited (MAX_ACTIVE_AGENTS=0, original behaviour) and MAX_ACTIVE_AGENTS=20 (as in the
end-to-end evaluation). Busy agents, triggers and the soft cap are covered by the functional tests.

Metrics: active agents as agents are created; final active / archived counts; reactivation success
(tool reported a reactivation, agent active afterwards, not re-created); history preservation (log,
working memory and description unchanged while archived, new task appended to the same log).

Run:
  python -m server.evals.lifecycle.simulate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

from ...agents.execution_agent import batch_manager
from ...agents.execution_agent.runtime import ExecutionResult
from ...agents.interaction_agent import tools
from ...config import get_settings
from ...services.conversation.summarization import SummaryState
from ...services.execution import get_agent_roster, get_execution_agent_logs, log_store
from ...services.execution.summarization import forget_agent_working_memories, get_agent_working_memory
from ..routing.evaluate import _clock, _use_folder

CAPACITIES = {"unlimited": 0, "capacity_20": 20}
N_AGENTS = 200
REUSE_EVERY = 5
SEED = 7
CHECKPOINTS = [25, 50, 100, 150, 200]  # agents created
START = datetime(2026, 12, 1, 9, 0)
DATASET = Path(__file__).resolve().parent.parent / "routing" / "scenarios.json"
RESULTS_DIR = Path(__file__).with_name("results")


def build_workload() -> List[dict]:
    """200 creations in order, plus a follow-up to a random earlier agent after every 5th creation."""
    agents = json.loads(DATASET.read_text(encoding="utf-8"))["agents"][:N_AGENTS]
    rng, ops = random.Random(SEED), []
    for i, agent in enumerate(agents):
        ops.append({"kind": "create", "name": agent["name"], "description": agent["description"],
                    "task": agent["requests"][0]["instructions"]})
        if (i + 1) % REUSE_EVERY == 0:
            earlier = agents[rng.randrange(0, i)]
            ops.append({"kind": "reuse", "name": earlier["name"], "description": "",
                        "task": f"Follow up: {earlier['requests'][0]['instructions']}"})
    return ops


def history(name: str) -> dict:
    """What archiving must not change: log bytes, working-memory bytes, description."""
    log_path = get_execution_agent_logs()._log_path(name)
    memory_path = log_path.with_suffix(".memory")
    return {"log": log_path.read_bytes() if log_path.exists() else b"",
            "memory": memory_path.read_bytes() if memory_path.exists() else b"",
            "description": get_agent_roster().get_description(name)}


async def fake_execute(agent_name, instructions, request_id=None):
    get_execution_agent_logs().record_agent_response(agent_name, f"Done: {instructions[:80]}")
    return ExecutionResult(agent_name=agent_name, success=True, response="done")


async def simulate(capacity: int, ops: List[dict], folder: Path) -> dict:
    get_settings().max_active_agents = capacity
    _use_folder(folder)
    batch_manager._busy_agents = Counter()
    forget_agent_working_memories()
    roster = get_agent_roster()

    series, reactivations = [], []
    last_seen: Dict[str, dict] = {}  # each agent's history right after its last operation
    created = 0
    with _clock(log_store) as clock:
        for step, op in enumerate(ops):
            clock["now"] = (START + timedelta(minutes=step)).strftime("%Y-%m-%d %H:%M:%S")
            name = op["name"]
            was_archived = roster.is_archived(name)
            before = history(name)

            result = tools.send_message_to_agent(name, op["task"], op["description"])
            await asyncio.sleep(0)  # let the fake execution write its response
            await asyncio.sleep(0)

            if op["kind"] == "create":
                created += 1
                get_agent_working_memory(name).write_summary_state(
                    SummaryState(summary_text=f"Summary: {op['task']}", last_index=1))
            after = history(name)
            if was_archived:
                reactivations.append({
                    "step": step, "agent": name,
                    "reactivated": result.payload.get("reactivated") is True
                    and not result.payload["new_agent_created"] and not roster.is_archived(name),
                    "history_preserved": before == last_seen[name]           # untouched while archived
                    and after["log"].startswith(before["log"])                # new task appended to the same log
                    and after["memory"] == before["memory"] and after["description"] == before["description"],
                })
            last_seen[name] = after
            series.append({"step": step, "created": created, "active": len(roster.get_agents()),
                           "archived": len(roster.get_agents(include_archived=True)) - len(roster.get_agents())})

    names = roster.get_agents(include_archived=True)
    at_created = {}
    for point in series:  # active count right after the N-th creation (and its follow-up, if any)
        at_created[point["created"]] = point["active"]
    return {
        "capacity": capacity or "unlimited",
        "agents_created": created,
        "reuses": sum(op["kind"] == "reuse" for op in ops),
        "active_by_agents_created": {str(n): at_created[n] for n in CHECKPOINTS},
        "max_active": max(p["active"] for p in series),
        "final_active": series[-1]["active"],
        "final_archived": series[-1]["archived"],
        "reactivations": len(reactivations),
        "reactivations_successful": sum(r["reactivated"] for r in reactivations),
        "reactivated_history_preserved": sum(r["history_preserved"] for r in reactivations),
        "history_preserved_all_agents": f"{sum(history(n) == last_seen[n] for n in names)}/{len(names)}",
        "series": [{"created": p["created"], "active": p["active"], "archived": p["archived"]} for p in series],
        "reactivation_details": reactivations,
    }


def plot_svg(results: Dict[str, dict], path: Path) -> None:
    """Line plot: active agents vs agents created. Static SVG (renders on GitHub), light and dark."""
    width, height, left, right, top, bottom = 640, 360, 56, 190, 44, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    x = lambda v: left + v / N_AGENTS * plot_w
    y = lambda v: top + plot_h - v / N_AGENTS * plot_h
    lines = {"unlimited": ("series-1", "Unlimited (original)"), "capacity_20": ("series-2", "MAX_ACTIVE_AGENTS = 20")}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
             'aria-label="Active agents as agents are created: unlimited grows to 200, capacity 20 stays at 20">',
             "<style>.bg{fill:#fff}.grid{stroke:#e7e7e7}.axis{stroke:#c2c2c2}.t1{fill:#191919}.t2{fill:#666}"
             ".series-1{stroke:#257de0}.dot-1{fill:#257de0}.series-2{stroke:#f47230}.dot-2{fill:#f47230}.ring{stroke:#fff}"
             "@media (prefers-color-scheme: dark){.bg{fill:#191919}.grid{stroke:#303030}.axis{stroke:#474747}"
             ".t1{fill:#efefef}.t2{fill:#9c9c9c}.series-1{stroke:#338ced}.dot-1{fill:#338ced}"
             ".series-2{stroke:#e76624}.dot-2{fill:#e76624}.ring{stroke:#191919}}</style>",
             f'<rect class="bg" width="{width}" height="{height}"/>',
             f'<text class="t1" x="{left}" y="22" font-size="15" font-weight="600">Active agents as more agents are created</text>']
    for v in range(0, N_AGENTS + 1, 50):  # gridlines and ticks (same scale on both axes)
        parts.append(f'<line class="grid" x1="{left}" x2="{left + plot_w}" y1="{y(v)}" y2="{y(v)}" stroke-width="1"/>')
        parts.append(f'<text class="t2" x="{left - 8}" y="{y(v) + 4}" font-size="12" text-anchor="end">{v}</text>')
        parts.append(f'<text class="t2" x="{x(v)}" y="{top + plot_h + 18}" font-size="12" text-anchor="middle">{v}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left + plot_w}" y1="{y(0)}" y2="{y(0)}" stroke-width="1"/>')
    parts.append(f'<text class="t2" x="{left + plot_w / 2}" y="{height - 10}" font-size="12" text-anchor="middle">Agents created</text>')
    parts.append(f'<text class="t2" x="14" y="{top + plot_h / 2}" font-size="12" text-anchor="middle" '
                 f'transform="rotate(-90 14 {top + plot_h / 2})">Active agents</text>')
    for key, (css, label) in lines.items():
        points = [(0, 0)] + [(p["created"], p["active"]) for p in results[key]["series"]]
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x(c):.1f},{y(a):.1f}" for i, (c, a) in enumerate(points))
        parts.append(f'<path class="{css}" d="{path_d}" fill="none" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        end_c, end_a = points[-1]
        dot = css.replace("series", "dot")
        parts.append(f'<circle class="{dot} ring" cx="{x(end_c):.1f}" cy="{y(end_a):.1f}" r="4" stroke-width="2"/>')
        parts.append(f'<text class="t1" x="{x(end_c) + 10:.1f}" y="{y(end_a) - 2:.1f}" font-size="12">{label}</text>')
        parts.append(f'<text class="t2" x="{x(end_c) + 10:.1f}" y="{y(end_a) + 13:.1f}" font-size="12">{end_a} active</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "lifecycle")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    settings = get_settings()
    saved = {"max_active_agents": settings.max_active_agents,
             "execution_summary_threshold": settings.execution_summary_threshold,
             "agent_name_matching": settings.agent_name_matching}
    saved_execute = tools._EXECUTION_BATCH_MANAGER.execute_agent
    settings.execution_summary_threshold = 0  # no background summarization (it would call an LLM)
    settings.agent_name_matching = "exact"
    tools._EXECUTION_BATCH_MANAGER.execute_agent = fake_execute

    ops = build_workload()
    results = {}
    try:
        for key, capacity in CAPACITIES.items():
            with tempfile.TemporaryDirectory() as tmp:
                results[key] = asyncio.run(simulate(capacity, ops, Path(tmp)))
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
        tools._EXECUTION_BATCH_MANAGER.execute_agent = saved_execute
        batch_manager._busy_agents = Counter()

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {k: {m: v for m, v in r.items() if m not in {"series", "reactivation_details"}} for k, r in results.items()}
    (args.out / "lifecycle_metrics.json").write_text(json.dumps(
        {"workload": {"agents": N_AGENTS, "reuse_every": REUSE_EVERY, "seed": SEED, "operations": len(ops)},
         "results": summary}, indent=2), encoding="utf-8")
    (args.out / "lifecycle_series.json").write_text(json.dumps(
        {k: {"series": r["series"], "reactivations": r["reactivation_details"]} for k, r in results.items()},
        indent=2), encoding="utf-8")
    plot_svg(results, args.out / "active_agents.svg")

    print(f"\nWorkload: {N_AGENTS} agents created, {summary['unlimited']['reuses']} follow-ups ({len(ops)} operations)\n")
    print("agents created     | " + " | ".join(f"{n:>4}" for n in CHECKPOINTS))
    for key, r in summary.items():
        print(f"{key:<18} | " + " | ".join(f"{r['active_by_agents_created'][str(n)]:>4}" for n in CHECKPOINTS))
    print()
    for key, r in summary.items():
        print(f"{key}: final active {r['final_active']}, archived {r['final_archived']}, "
              f"reactivations {r['reactivations_successful']}/{r['reactivations']}, "
              f"history kept on reactivation {r['reactivated_history_preserved']}/{r['reactivations']}, "
              f"history kept (all agents) {r['history_preserved_all_agents']}")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
