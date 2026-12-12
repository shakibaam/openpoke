"""Per-agent working memory for execution agents, reusing conversation summarization."""

from __future__ import annotations

import asyncio
from pathlib import Path
from textwrap import dedent
from typing import Dict, Set

from ...config import get_settings
from ...logging_config import logger
from ..conversation.summarization.summarizer import summarize_conversation
from ..conversation.summarization.working_memory_log import WorkingMemoryLog
from .log_store import _slugify, get_execution_agent_logs

EXECUTION_SUMMARY_PROMPT = dedent(
    """
    You maintain the working memory of an execution agent that runs email and trigger tasks for a user.
    Rebuild the summary from scratch, merging the existing summary with the new log entries.
    Keep requests, actions taken, people, email addresses, subjects, IDs (thread, draft, message,
    trigger), results, errors and open follow-ups. Drop raw tool output that is no longer needed.
    Do not invent facts. Use concise bullet points.
    """
).strip()

_memories: Dict[str, WorkingMemoryLog] = {}
_pending: Set[str] = set()
_running: Set[str] = set()


class _AgentLog:
    """Gives summarize_conversation the iter_entries() it expects, for one agent."""

    def __init__(self, agent_name: str) -> None:
        self._agent_name = agent_name

    def iter_entries(self):
        return get_execution_agent_logs().iter_entries(self._agent_name)


def _memory_path(agent_name: str):
    return get_execution_agent_logs()._log_path(agent_name).with_suffix(".memory")


def get_agent_working_memory(agent_name: str) -> WorkingMemoryLog:
    """One working-memory file per agent: <slug>.memory next to <slug>.log."""
    key = str(_memory_path(agent_name))
    if key not in _memories:
        _memories[key] = WorkingMemoryLog(Path(key))
    return _memories[key]


def peek_agent_working_memory(agent_name: str) -> WorkingMemoryLog:
    """The registered working memory if there is one, else a temporary object that is not kept.

    Used to read archived agents without registering them again. Only registered objects write
    (appends and summaries go through get_agent_working_memory), so reading through a temporary one
    sees either the old or the new file (summaries are replaced atomically)."""
    path = _memory_path(agent_name)
    return _memories.get(str(path)) or WorkingMemoryLog(path)


def release_agent_working_memory(agent_name: str) -> bool:
    """Drop the agent's working-memory object (the file stays). Kept while a summarization runs for the
    agent, because that worker holds the object and its lock. A pending one that has not started yet
    gets the object again through get_agent_working_memory when it runs."""
    slug = _slugify(agent_name)
    if any(_slugify(name) == slug for name in _running):
        return False
    return _memories.pop(str(_memory_path(agent_name)), None) is not None


def forget_agent_working_memories() -> None:
    """Drop cached working memories (used when all execution logs are cleared)."""
    _memories.clear()


async def summarize_agent(agent_name: str) -> bool:
    settings = get_settings()
    summarized = await summarize_conversation(
        conversation_log=_AgentLog(agent_name),
        working_memory_log=get_agent_working_memory(agent_name),
        threshold=settings.execution_summary_threshold,
        tail_size=settings.execution_summary_tail_size,
        system_prompt=EXECUTION_SUMMARY_PROMPT,
        enabled=settings.execution_summarization_enabled,
    )
    if summarized:
        state = get_agent_working_memory(agent_name).load_summary_state()
        logger.info(
            f"[{agent_name}] Execution history summarized: entries 0-{state.last_index} are now in the "
            f"working memory ({len(state.summary_text)} chars)"
        )
    return summarized


# Same pattern as conversation/summarization/scheduler.py, with one flag per agent.
def schedule_agent_summarization(agent_name: str) -> None:
    _pending.add(agent_name)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if agent_name not in _running:
        loop.create_task(_run_worker(agent_name))


async def _run_worker(agent_name: str) -> None:
    if agent_name in _running:
        return
    _running.add(agent_name)
    try:
        while agent_name in _pending:
            _pending.discard(agent_name)
            try:
                await summarize_agent(agent_name)
            except Exception as exc:
                logger.error(f"[{agent_name}] execution summarization failed: {exc}")
    finally:
        _running.discard(agent_name)


__all__ = [
    "EXECUTION_SUMMARY_PROMPT",
    "forget_agent_working_memories",
    "get_agent_working_memory",
    "peek_agent_working_memory",
    "release_agent_working_memory",
    "schedule_agent_summarization",
    "summarize_agent",
]
