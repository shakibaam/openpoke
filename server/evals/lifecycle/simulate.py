"""Evaluation 1 (offline, no LLM): agent lifecycle while 200 agents are created one after another.

Every operation goes through the real send_message_to_agent, so the real roster, capacity check,
least-recently-used archiving and reactivation run unchanged. Only the execution itself is replaced:
the fake writes an agent_response to the log, like a finished execution, and sends nothing anywhere.

Stream (same for every capacity, seeded):
  - 200 agents are created in order (names and descriptions from the routing dataset), one per minute.
  - After every 5th creation, one earlier agent gets a new task (40 reuses). If it was archived, it is reactivated.
  - Protected agents: #1 and #4 stay busy for the whole run, #2 has an active trigger, #6 a paused trigger,
    #8 a completed trigger (which must NOT protect it).
  - Burst (parallel long-running work) from creation #120 to #135: the 30 most recently used agents are
    busy, and so is every agent created during the burst. A capacity below 30 runs out of agents it may
    archive (soft cap); capacity 50 still has idle agents to archive.
  - Every 3rd agent gets a working-memory summary, to check it survives archiving.

Checks after every operation: active and archived counts; unsafe archiving (a busy agent, an agent with an
active or paused trigger, or the target itself was archived); capacity violations and their reasons;
history (log, working memory, description) of every agent unchanged while archived and continued on reuse.

Run:
  python -m server.evals.lifecycle.simulate              # capacities 0 (unlimited), 10, 20, 50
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
from ...services import triggers as triggers_module
from ...services.conversation.summarization import SummaryState
from ...services.execution import get_agent_roster, get_execution_agent_logs, lifecycle, log_store
from ...services.execution.summarization import forget_agent_working_memories, get_agent_working_memory
from ..routing.evaluate import _clock, _use_folder

CAPACITIES = [0, 10, 20, 50]
N_AGENTS = 200
REUSE_EVERY = 5
SEED = 7
BUSY = [1, 4]
TRIGGERS = {2: "active", 6: "paused", 8: "completed"}
BURST_START, BURST_END, BURST_SIZE = 120, 135, 30
SUMMARY_EVERY = 3
START = datetime(2026, 12, 1, 9, 0)
DATASET = Path(__file__).resolve().parent.parent / "routing" / "scenarios.json"
RESULTS_DIR = Path(__file__).with_name("results")
CHECKPOINTS = [25, 50, 100, 150, 200, 240]


def _agents() -> List[dict]:
    """200 agents (name, description, first task) in creation order, from the routing dataset."""
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    return [{"name": a["name"], "description": a["description"], "task": a["requests"][0]["instructions"]}
            for a in data["agents"]][:N_AGENTS]


def _operations(agents: List[dict]) -> List[dict]:
    """Creations in order, plus a reuse of a random earlier agent after every 5th creation."""
    rng, ops = random.Random(SEED), []
    for i, agent in enumerate(agents):
        ops.append({"kind": "create", "index": i, "name": agent["name"], "task": agent["task"]})
        if (i + 1) % REUSE_EVERY == 0 and i > 0:
            j = rng.randrange(0, i)  # an earlier agent, possibly archived by now
            ops.append({"kind": "reuse", "index": j, "name": agents[j]["name"], "task": f"Follow up: {agents[j]['task']}"})
    return ops


def _snapshot(name: str) -> dict:
    """Everything that must survive archiving: log bytes, working-memory bytes, description."""
    log_path = get_execution_agent_logs()._log_path(name)
    memory_path = log_path.with_suffix(".memory")
    return {"log": log_path.read_bytes() if log_path.exists() else b"",
            "memory": memory_path.read_bytes() if memory_path.exists() else None,
            "description": get_agent_roster().get_description(name)}


async def _fake_execute(agent_name, instructions, request_id=None):
    get_execution_agent_logs().record_agent_response(agent_name, f"Done: {instructions[:80]}")
    return ExecutionResult(agent_name=agent_name, success=True, response="done")


async def _run(capacity: int, agents: List[dict], ops: List[dict], folder: Path) -> dict:
    settings = get_settings()
    settings.max_active_agents = capacity
    _use_folder(folder)
    triggers_module._trigger_service = triggers_module.TriggerService(triggers_module.TriggerStore(folder / "triggers.db"))
    batch_manager._busy_agents = Counter()
    forget_agent_working_memories()
    roster = get_agent_roster()
    names = [a["name"] for a in agents]

    series, violations, reactivations = [], [], []
    unsafe, mismatched_payloads = [], 0
    expected: Dict[str, dict] = {}  # last known history of each agent
    protected_triggers: set = set()
    burst: List[str] = []
    created = 0

    with _clock(log_store) as clock:
        for step, op in enumerate(ops):
            clock["now"] = (START + timedelta(minutes=step)).strftime("%Y-%m-%d %H:%M:%S")
            name = op["name"]

            # Burst of busy agents (released later): the most recently created ones.
            if op["kind"] == "create" and op["index"] == BURST_START:
                burst = sorted(roster.get_agents(), key=lifecycle.last_used)[-BURST_SIZE:]
                for b in burst:
                    batch_manager.mark_agent_busy(b)
            if op["kind"] == "create" and op["index"] == BURST_END:
                for b in burst:
                    batch_manager.mark_agent_idle(b)
                burst = []

            archived_before = set(n for n in roster.get_agents(include_archived=True) if roster.is_archived(n))
            protected = set(batch_manager.busy_agent_names()) | protected_triggers
            was_archived = roster.is_archived(name)
            if was_archived:
                before = _snapshot(name)
                unchanged_while_archived = before == expected[name]

            result = tools.send_message_to_agent(name, op["task"], agents[op["index"]]["description"])
            await asyncio.sleep(0)  # let the fake execution write its response
            await asyncio.sleep(0)

            if op["kind"] == "create":
                created += 1
                i = op["index"]
                if i in BUSY:
                    batch_manager.mark_agent_busy(name)  # long-running for the whole run
                if burst and name not in burst:
                    batch_manager.mark_agent_busy(name)  # created during the burst: busy until it ends
                    burst.append(name)
                if i in TRIGGERS:
                    triggers_module.get_trigger_service().create_trigger(
                        agent_name=name, payload="reminder", start_time="2030-01-01T09:00:00", status=TRIGGERS[i])
                    if TRIGGERS[i] in lifecycle.BLOCKING_TRIGGER_STATUSES:
                        protected_triggers.add(name)
                if i % SUMMARY_EVERY == 0:
                    get_agent_working_memory(name).write_summary_state(
                        SummaryState(summary_text=f"Summary of {name}: {op['task']}", last_index=1))

            archived_after = set(n for n in roster.get_agents(include_archived=True) if roster.is_archived(n))
            newly_archived = archived_after - archived_before
            for victim in sorted(newly_archived):
                if victim in protected or victim == name:
                    unsafe.append({"step": step, "agent": victim, "target": name})
            if sorted(newly_archived) != sorted(result.payload.get("archived_agents", [])):
                mismatched_payloads += 1

            after = _snapshot(name)
            if was_archived:
                reactivations.append({
                    "step": step, "agent": name,
                    "reactivated_flag": result.payload.get("reactivated") is True,
                    "active_after": not roster.is_archived(name),
                    "history_unchanged_while_archived": unchanged_while_archived,
                    "log_continued": after["log"].startswith(before["log"]) and len(after["log"]) > len(before["log"]),
                    "memory_kept": after["memory"] == before["memory"],
                    "description_kept": after["description"] == agents[op["index"]]["description"].strip(),
                })
            expected[name] = after

            active = roster.get_agents()
            if capacity and len(active) > capacity:
                blockers = Counter()
                eligible_left = 0
                for other in active:
                    if other == name:
                        continue
                    reasons = lifecycle.archive_blockers(other)
                    eligible_left += not reasons
                    blockers.update(reasons)
                violations.append({"step": step, "active": len(active), "over_by": len(active) - capacity,
                                   "eligible_left": eligible_left, "blockers": dict(blockers)})
            series.append({"step": step, "created": created, "active": len(active), "archived": len(archived_after)})

    # Final check: every agent's history is exactly what it was after its last operation.
    preserved = sum(_snapshot(n) == expected[n] for n in names)
    final_triggered = {n for n in names if lifecycle.blocking_triggers(n)}
    always_protected = [names[i] for i in BUSY] + sorted(protected_triggers)
    return {
        "capacity": capacity or "unlimited",
        "operations": len(ops),
        "final_active": series[-1]["active"],
        "final_archived": series[-1]["archived"],
        "max_active": max(p["active"] for p in series),
        "mean_active": round(sum(p["active"] for p in series) / len(series), 1),
        "active_at_step": {str(s): series[min(s, len(series)) - 1]["active"] for s in CHECKPOINTS},
        "reactivations": len(reactivations),
        "reactivations_successful": sum(all(v for k, v in r.items() if k not in {"step", "agent"}) for r in reactivations),
        "unsafe_archivings": len(unsafe),
        "unsafe_details": unsafe,
        "payload_mismatches": mismatched_payloads,
        "history_preserved": f"{preserved}/{len(names)}",
        "capacity_violations": len(violations),
        "violations_with_eligible_agents_left": sum(v["eligible_left"] > 0 for v in violations),
        "max_over_by": max((v["over_by"] for v in violations), default=0),
        "violation_reasons": dict(sum((Counter(v["blockers"]) for v in violations), Counter())),
        "violation_steps": [v["step"] for v in violations],
        "protected_by_trigger_at_end": sorted(final_triggered),
        "protected_agents_still_active": all(not roster.is_archived(n) for n in always_protected),
        "series": series,
        "reactivation_details": reactivations,
    }


def _print(results: List[dict]) -> None:
    print()
    header = ["capacity", "max active", "final active", "archived", "reactivations ok", "unsafe",
              "history kept", "violations", "reasons (agent-steps)"]
    rows = [[str(r["capacity"]), str(r["max_active"]), str(r["final_active"]), str(r["final_archived"]),
             f"{r['reactivations_successful']}/{r['reactivations']}", str(r["unsafe_archivings"]),
             r["history_preserved"], f"{r['capacity_violations']} (max +{r['max_over_by']})",
             ", ".join(f"{k}: {v}" for k, v in r["violation_reasons"].items()) or "-"] for r in results]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)]
    print(" | ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths)))
    print("\nActive agents after operation:", ", ".join(map(str, CHECKPOINTS)))
    for r in results:
        print(f"  {str(r['capacity']):>9}: " + ", ".join(str(r["active_at_step"][str(s)]) for s in CHECKPOINTS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "lifecycle")
    args = parser.parse_args()
    logging.disable(logging.WARNING)  # soft-cap warnings are expected here; they are counted instead

    settings = get_settings()
    saved = {"max_active_agents": settings.max_active_agents,
             "execution_summary_threshold": settings.execution_summary_threshold,
             "agent_name_matching": settings.agent_name_matching}
    saved_execute = tools._EXECUTION_BATCH_MANAGER.execute_agent
    saved_triggers = triggers_module._trigger_service
    settings.execution_summary_threshold = 0  # no background summarization (it would call an LLM)
    settings.agent_name_matching = "exact"
    tools._EXECUTION_BATCH_MANAGER.execute_agent = _fake_execute

    agents = _agents()
    ops = _operations(agents)
    results = []
    try:
        for capacity in CAPACITIES:
            with tempfile.TemporaryDirectory() as tmp:
                results.append(asyncio.run(_run(capacity, agents, ops, Path(tmp))))
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
        tools._EXECUTION_BATCH_MANAGER.execute_agent = saved_execute
        triggers_module._trigger_service = saved_triggers
        batch_manager._busy_agents = Counter()

    args.out.mkdir(parents=True, exist_ok=True)
    summary = [{k: v for k, v in r.items() if k not in {"series", "reactivation_details", "unsafe_details"}}
               for r in results]
    (args.out / "lifecycle_metrics.json").write_text(json.dumps(
        {"setup": {"agents": N_AGENTS, "operations": len(ops), "reuse_every": REUSE_EVERY, "seed": SEED,
                   "busy_agents": BUSY, "triggers": TRIGGERS, "burst": [BURST_START, BURST_END, BURST_SIZE]},
         "results": summary}, indent=2), encoding="utf-8")
    (args.out / "lifecycle_series.json").write_text(json.dumps(
        {str(r["capacity"]): {"series": r["series"], "reactivations": r["reactivation_details"],
                              "unsafe": r["unsafe_details"]} for r in results}, indent=2), encoding="utf-8")
    _print(results)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
