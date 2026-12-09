"""Agent cards: short facts about each execution agent, built from data that already exists.

Nothing here is stored separately: requests and last-used time come from the execution log,
the summary from the agent's working memory (Problem 1), the description from the roster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import Iterable, List, Set

from .log_store import get_execution_agent_logs
from .roster import get_agent_roster
from .summarization import get_agent_working_memory

RECENT_TASKS = 5          # requests kept per agent
TASK_CHARS = 200          # per request, in the retrieval document
SUMMARY_CHARS = 1_000     # summary part of the retrieval document
PROMPT_TASKS = 3          # requests shown in the prompt
PROMPT_TASK_CHARS = 150
PROMPT_SUMMARY_CHARS = 300


@dataclass
class AgentCard:
    name: str
    description: str = ""
    recent_tasks: List[str] = field(default_factory=list)  # oldest first
    summary: str = ""
    last_used: str = ""
    busy: bool = False


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def build_card(name: str, busy_names: Set[str] = frozenset()) -> AgentCard:
    requests, last_used = [], ""
    for tag, timestamp, payload in get_execution_agent_logs().iter_entries(name):
        last_used = timestamp or last_used
        if tag == "agent_request":
            requests.append(payload)
    description = get_agent_roster().get_description(name) or (requests[0] if requests else "")
    return AgentCard(
        name=name,
        description=_short(description, TASK_CHARS),
        recent_tasks=requests[-RECENT_TASKS:],
        summary=get_agent_working_memory(name).load_summary_state().summary_text.strip(),
        last_used=last_used,
        busy=name in busy_names,
    )


def build_cards(names: Iterable[str], busy_names: Set[str] = frozenset()) -> List[AgentCard]:
    return [build_card(name, busy_names) for name in names]


def agent_document(card: AgentCard) -> str:
    """Text used for retrieval, most important first (the embedding model truncates long input)."""
    parts = [card.name, card.description]
    parts += [_short(task, TASK_CHARS) for task in reversed(card.recent_tasks)]  # newest first
    if card.summary:
        parts.append(_short(card.summary, SUMMARY_CHARS))
    return "\n".join(part for part in parts if part)


def render_cards(cards: List[AgentCard]) -> str:
    """The <active_agents> body: only the selected agents, with concise metadata."""
    if not cards:
        return "None"
    blocks = []
    for card in cards:
        lines = [
            f'<agent name="{escape(card.name, quote=True)}" status="{"busy" if card.busy else "idle"}"'
            f' last_used="{escape(card.last_used, quote=True)}">'
        ]
        if card.description:
            lines.append(f"description: {escape(card.description, quote=False)}")
        tasks = card.recent_tasks[-PROMPT_TASKS:]
        if tasks:
            lines.append("recent tasks:")
            lines += [f"- {escape(_short(t, PROMPT_TASK_CHARS), quote=False)}" for t in reversed(tasks)]
        if card.summary:
            lines.append(f"summary: {escape(_short(card.summary, PROMPT_SUMMARY_CHARS), quote=False)}")
        lines.append("</agent>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
