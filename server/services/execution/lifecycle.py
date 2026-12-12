"""Agent lifecycle: decide whether an execution agent can be archived safely, and archive it.

Archiving hides the agent from routing (roster status) and offloads its in-memory state: the cached
card history and the working-memory object. Its log, description, working memory on disk and its
embedding stay, so it remains searchable, and sending it a message reactivates it; its history is
then read from disk again when needed. The only
agents kept active are those that must keep running: busy agents and agents with live triggers.
"""

from typing import List

from ...config import get_settings
from ...logging_config import logger
from .log_store import get_execution_agent_logs
from .roster import get_agent_roster

BLOCKING_TRIGGER_STATUSES = {"active", "paused"}  # "paused" can be resumed; "completed" never fires again


def blocking_triggers(agent_name: str) -> List[int]:
    """Ids of the agent's triggers that are active or paused."""
    from ..triggers import get_trigger_service  # lazy: keeps roster imports light

    triggers = get_trigger_service().list_triggers(agent_name=agent_name)
    return [t.id for t in triggers if t.status in BLOCKING_TRIGGER_STATUSES]


def archive_blockers(agent_name: str) -> List[str]:
    """Reasons the agent must stay active; an empty list means it is safe to archive."""
    from ...agents.execution_agent.batch_manager import busy_agent_names  # lazy: avoids circular import

    roster = get_agent_roster()
    if roster.get_status(agent_name) is None:
        return ["not in roster"]
    if roster.is_archived(agent_name):
        return ["already archived"]

    reasons = []
    if agent_name in busy_agent_names():
        reasons.append("execution submitted or running")
    if blocking_triggers(agent_name):
        reasons.append("active or paused trigger")
    return reasons


def can_archive(agent_name: str) -> bool:
    return not archive_blockers(agent_name)


def archive_agent(agent_name: str) -> bool:
    """Archive the agent if it is safe; returns True if it was archived."""
    roster = get_agent_roster()
    roster.load()
    reasons = archive_blockers(agent_name)
    if reasons:
        logger.info(f"Not archiving agent '{agent_name}': {', '.join(reasons)}")
        return False
    roster.archive(agent_name)
    offload_agent(agent_name)
    logger.info(f"Archived agent: {agent_name}")
    return True


def offload_agent(agent_name: str) -> None:
    """Release the archived agent's in-memory state; everything on disk and its embedding stay."""
    from .agent_cards import offload_history  # lazy: keeps lifecycle imports light
    from .agent_retrieval import remember_archived_agent
    from .summarization import release_agent_working_memory

    remember_archived_agent(agent_name)  # before the cached history goes
    offload_history(agent_name)
    release_agent_working_memory(agent_name)


def last_used(agent_name: str) -> str:
    """Timestamp of the agent's latest log entry ("" if it has none, which sorts as oldest)."""
    recent = get_execution_agent_logs().load_recent(agent_name, limit=1)
    return recent[0][1] if recent else ""


def make_room(incoming_agent: str) -> List[str]:
    """Before an agent becomes active (created or reactivated), archive the least recently used
    eligible agents so that active agents stay within max_active_agents. Returns the archived names.

    Soft cap: if too few agents can be archived, the incoming agent is still allowed."""
    limit = get_settings().max_active_agents
    if limit <= 0:
        return []

    roster = get_agent_roster()
    active = [name for name in roster.get_agents() if name != incoming_agent]
    excess = len(active) + 1 - limit
    if excess <= 0:
        return []

    eligible = [name for name in active if can_archive(name)]
    # Oldest first; sorted() is stable, so ties (and missing timestamps) keep roster order, oldest created first.
    eligible.sort(key=last_used)
    archived = eligible[:excess]
    for name in archived:
        roster.archive(name)
        offload_agent(name)
        logger.info(f"Archived agent (least recently used): {name}")
    if len(archived) < excess:
        logger.warning(
            f"Active agents will exceed MAX_ACTIVE_AGENTS={limit}: "
            f"{len(active) + 1 - len(archived)} active, the rest are busy or have triggers"
        )
    return archived
