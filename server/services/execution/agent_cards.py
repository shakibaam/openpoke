"""Agent cards: short facts about each execution agent, built from data that already exists.

Nothing here is stored separately: requests and last-used time come from the execution log,
the summary from the agent's working memory (Problem 1), the description from the roster.

The history part of a card (requests, last-used time, summary) is cached per agent and rebuilt only
when the agent's .log or .memory file changes. Description, archived and busy are read fresh each time.

Archived agents are offloaded: their cached history is dropped (offload_history) and read_archived_card
builds their card from the files without caching it again. Retrieval keeps their embeddings instead.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from html import escape
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .log_store import get_execution_agent_logs
from .roster import get_agent_roster
from .summarization import get_agent_working_memory, peek_agent_working_memory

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
    archived: bool = False


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass(frozen=True)
class _History:
    """The part of a card that comes from the agent's files."""
    first_request: str
    recent_tasks: Tuple[str, ...]
    last_used: str
    summary: str


_FileSignature = Optional[Tuple[int, int, int]]  # (mtime_ns, size, inode); None if the file is missing
_history_cache: Dict[str, Tuple[Tuple[_FileSignature, _FileSignature], _History]] = {}
_cache_lock = threading.Lock()


def _signature(path) -> _FileSignature:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def _read_history(name: str) -> _History:
    """Read the agent's whole log and working memory (the expensive part)."""
    requests, last_used = [], ""
    for tag, timestamp, payload in get_execution_agent_logs().iter_entries(name):
        last_used = timestamp or last_used
        if tag == "agent_request":
            requests.append(payload)
    return _History(
        first_request=requests[0] if requests else "",
        recent_tasks=tuple(requests[-RECENT_TASKS:]),
        last_used=last_used,
        summary=peek_agent_working_memory(name).load_summary_state().summary_text.strip(),
    )


def _history(name: str, cached: bool = True) -> _History:
    """Cached history, rebuilt when the .log or .memory file signature changes.

    Signatures are taken before reading: a write during the read leaves a stale signature in the
    cache, so the next call rebuilds the card instead of keeping half-old content."""
    get_agent_working_memory(name)  # creates an empty .memory file if missing, as before
    if not cached:
        return _read_history(name)
    signatures = history_signatures(name)
    with _cache_lock:
        hit = _history_cache.get(name)
    if hit is not None and hit[0] == signatures:
        return hit[1]
    history = _read_history(name)
    with _cache_lock:
        _history_cache[name] = (signatures, history)
    return history


def history_signatures(name: str) -> Tuple[_FileSignature, _FileSignature]:
    """Signatures of the agent's .log and .memory files: when they are unchanged, so is its history."""
    log_path = get_execution_agent_logs()._log_path(name)
    return _signature(log_path), _signature(log_path.with_suffix(".memory"))


def clear_card_cache() -> None:
    with _cache_lock:
        _history_cache.clear()


def cached_card(name: str) -> Optional[Tuple[Tuple[_FileSignature, _FileSignature], AgentCard]]:
    """(file signatures, card) from the history cache, without reading files; None if not cached."""
    with _cache_lock:
        hit = _history_cache.get(name)
    return None if hit is None else (hit[0], _card(name, hit[1], frozenset()))


def offload_history(name: str) -> bool:
    """Drop the agent's cached history (archiving). It is read again from disk when needed."""
    with _cache_lock:
        return _history_cache.pop(name, None) is not None


def read_archived_card(name: str, busy_names: Set[str] = frozenset()) -> Tuple[Tuple[_FileSignature, _FileSignature], AgentCard]:
    """(file signatures, card) for an archived agent, read from disk and not cached.

    The signatures are taken before reading, so a write during the read makes them stale, never the card."""
    peek_agent_working_memory(name)  # creates an empty .memory file if missing, like build_card
    signatures = history_signatures(name)
    return signatures, _card(name, _read_history(name), busy_names)


def build_card(name: str, busy_names: Set[str] = frozenset(), cached: bool = True) -> AgentCard:
    return _card(name, _history(name, cached), busy_names)


def _card(name: str, history: _History, busy_names: Set[str]) -> AgentCard:
    roster = get_agent_roster()
    description = roster.get_description(name) or history.first_request
    return AgentCard(
        name=name,
        description=_short(description, TASK_CHARS),
        recent_tasks=list(history.recent_tasks),
        summary=history.summary,
        last_used=history.last_used,
        busy=name in busy_names,
        archived=roster.is_archived(name),
    )


def build_cards(names: Iterable[str], busy_names: Set[str] = frozenset(), cached: bool = True) -> List[AgentCard]:
    return [build_card(name, busy_names, cached) for name in names]


def agent_document(card: AgentCard) -> str:
    """Text used for retrieval, most important first (the embedding model truncates long input)."""
    parts = [card.name, card.description]
    parts += [_short(task, TASK_CHARS) for task in reversed(card.recent_tasks)]  # newest first
    if card.summary:
        parts.append(_short(card.summary, SUMMARY_CHARS))
    return "\n".join(part for part in parts if part)


def render_cards(cards: List[AgentCard], show_lifecycle: bool = False) -> str:
    """The <active_agents> body: only the selected agents, with concise metadata.

    show_lifecycle adds lifecycle="active|archived" (dense_threshold mode, which also lists archived agents);
    off by default so the other modes render exactly as before."""
    if not cards:
        return "None"
    blocks = []
    for card in cards:
        lifecycle = f' lifecycle="{"archived" if card.archived else "active"}"' if show_lifecycle else ""
        lines = [
            f'<agent name="{escape(card.name, quote=True)}"{lifecycle} status="{"busy" if card.busy else "idle"}"'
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
