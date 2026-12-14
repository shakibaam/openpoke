"""Synthetic agents for benchmark.py.

Nothing is stored per agent: agent i's name, history, summary and query are pure functions of i (and the entry
number j), so 5,000 agents x 400 entries need no stored data. Sizes, topics and seeds are in benchmark_dataset.json.

Example, agent 3 (topic "dentist"):
    name     Agent 00003 dentist
    entry 0  agent_request   dentist task 0 for proj3: check the proj3 dentist details and report back with ...
    entry 1  agent_action    Calling task_email_search with: {"query": "proj3 1"}
    entry 2  tool_response   task_email_search: message 2 about proj3 message 2 about proj3 ... (500 chars)
    entry 3  agent_response  Done with step 3 for proj3.
    query    follow up on the proj3 dentist
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from ...services.conversation.summarization import SummaryState
from ...services.conversation.summarization.working_memory_log import WorkingMemoryLog
from ...services.execution import log_store, summarization

CONFIG = json.loads(Path(__file__).with_name("benchmark_dataset.json").read_text(encoding="utf-8"))
TOPICS = CONFIG["topics"]
ACTIVE = CONFIG["active_agents"]  # MAX_ACTIVE_AGENTS: the newest 20 agents are active, the rest archived
TIMESTAMP = "2026-12-01 10:00:00"
SUMMARIZED_FROM = 48  # summarization threshold 40 + tail 8: agents with >= 48 entries have a summary
UNSUMMARIZED_TAIL = 8


def topic(i: int) -> str:
    return TOPICS[i % len(TOPICS)]


def agent_name(i: int) -> str:
    return f"Agent {i:05d} {topic(i)}"


def request_text(i: int, j: int, prefix: str = "") -> str:
    t = topic(i)
    return f"{prefix}{t} task {j} for proj{i}: check the proj{i} {t} details and report back with dates, names and amounts"[:200]


def entry(i: int, j: int) -> Tuple[str, str]:
    """Entry j of agent i: a request, a tool call, a 500-character tool response and a reply, in turn."""
    kind = j % 4
    if kind == 0:
        return "agent_request", request_text(i, j)
    if kind == 1:
        return "agent_action", f'Calling task_email_search with: {{"query": "proj{i} {j}"}}'
    if kind == 2:
        return "tool_response", ("task_email_search: " + f"message {j} about proj{i} " * 40)[:500]
    return "agent_response", f"Done with step {j} for proj{i}."


def entry_lines(i: int, entries: int) -> List[Tuple[str, str]]:
    return [entry(i, j) for j in range(entries)]


def summary_text(i: int) -> str:
    return (f"- Agent for proj{i} {topic(i)} tasks. " * 30)[:1000]


def query_for(i: int) -> str:
    return f"follow up on the proj{i} {topic(i)}"


def update_entries(i: int, step: int) -> List[Tuple[str, str]]:
    """History update number `step` for agent i: one new request and its response."""
    return [("agent_request", request_text(i, 10_000 + step, prefix=f"update{step} ")),
            ("agent_response", f"Update {step} done for proj{i}.")]


def line(tag: str, payload: str) -> str:
    return f'<{tag} timestamp="{TIMESTAMP}">{log_store._encode_payload(payload)}</{tag}>\n'


def build_dataset(folder: Path, n: int, entries: int) -> None:
    """n agents (the newest ACTIVE active, the rest archived); a .log and a .memory file per agent, as the app writes them."""
    folder.mkdir(parents=True)
    agents = []
    for i in range(n):
        name = agent_name(i)
        slug = log_store._slugify(name)
        rows = entry_lines(i, entries)
        (folder / f"{slug}.log").write_text("".join(line(t, p) for t, p in rows), encoding="utf-8")
        summarized = entries >= SUMMARIZED_FROM
        state = SummaryState(summary_text=summary_text(i) if summarized else "",
                             last_index=entries - 9 if summarized else -1, updated_at=None, unsummarized_entries=[])
        WorkingMemoryLog(folder / f"{slug}.memory").write_summary_state(state)
        with (folder / f"{slug}.memory").open("a", encoding="utf-8") as handle:
            for t, p in rows[-UNSUMMARIZED_TAIL:] if summarized else rows:
                handle.write(line(t, p))
        # empty description: each card falls back to the agent's first request
        agents.append({"name": name, "description": "", "status": "active" if i >= n - ACTIVE else "archived"})
    (folder / "roster.json").write_text(json.dumps(agents), encoding="utf-8")


def append_history(i: int, step: int) -> None:
    """Apply a history update to agent i in the active dataset: the .log and its .memory mirror."""
    name = agent_name(i)
    path = log_store.get_execution_agent_logs()._log_path(name)
    memory = summarization.get_agent_working_memory(name)
    for tag, payload in update_entries(i, step):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line(tag, payload))
        memory.append_entry(tag, payload, TIMESTAMP)
