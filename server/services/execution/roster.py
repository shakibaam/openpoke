"""Agent roster: the name and short description of every execution agent."""

import json
import fcntl
import time
from pathlib import Path
from typing import Optional

from ...logging_config import logger
from .log_store import _slugify


ACTIVE, ARCHIVED = "active", "archived"


class AgentRoster:
    """Stores [{"name": ..., "description": ..., "status": "active" | "archived"}] in a JSON file.

    Older roster files still load: a plain list of names gets an empty description, and an entry
    without "status" is active. archive() only flips the status; lifecycle.archive_agent also offloads
    the agent's in-memory state. Logs and working memory on disk stay.

    _index maps each name to its entry (the same dict object as in _agents), so lookups do not scan the
    roster. _agents keeps the order and is what gets saved. If a hand-edited file repeats a name, the
    first entry wins, as with the earlier linear scan."""

    def __init__(self, roster_path: Path):
        self._roster_path = roster_path
        self._agents: list[dict] = []
        self._index: dict[str, dict] = {}
        self.load()

    def _reindex(self) -> None:
        self._index = {}
        for agent in self._agents:
            self._index.setdefault(agent["name"], agent)

    def load(self) -> None:
        """Load agent names from roster.json."""
        if self._roster_path.exists():
            try:
                with open(self._roster_path, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self._agents = [
                            item if isinstance(item, dict) else {"name": str(item), "description": ""}
                            for item in data
                        ]
                        for agent in self._agents:
                            agent.setdefault("status", ACTIVE)
            except Exception as exc:
                logger.warning(f"Failed to load roster.json: {exc}")
                self._agents = []
        else:
            self._agents = []
            self.save()
        self._reindex()

    def save(self) -> None:
        """Save agent names to roster.json with file locking."""
        max_retries = 5
        retry_delay = 0.1

        for attempt in range(max_retries):
            try:
                self._roster_path.parent.mkdir(parents=True, exist_ok=True)

                # Open file and acquire exclusive lock
                with open(self._roster_path, 'w') as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        json.dump(self._agents, f, indent=2)
                        return
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

            except BlockingIOError:
                # Lock is held by another process
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    logger.warning("Failed to acquire lock on roster.json after retries")
            except Exception as exc:
                logger.warning(f"Failed to save roster.json: {exc}")
                break

    def add_agent(self, agent_name: str, description: str = "") -> None:
        """Add an agent to the roster if not already present (archived agents count as present)."""
        if agent_name not in self._index:
            entry = {"name": agent_name, "description": description.strip(), "status": ACTIVE}
            self._agents.append(entry)
            self._index[agent_name] = entry
            self.save()

    def get_agents(self, include_archived: bool = False) -> list[str]:
        """Names of active agents (used for routing); all agents with include_archived=True."""
        return [agent["name"] for agent in self._agents if include_archived or agent["status"] == ACTIVE]

    def get_status(self, agent_name: str) -> Optional[str]:
        """"active", "archived", or None if the agent is not in the roster."""
        agent = self._index.get(agent_name)
        return agent["status"] if agent else None

    def is_archived(self, agent_name: str) -> bool:
        return self.get_status(agent_name) == ARCHIVED

    def archive(self, agent_name: str) -> bool:
        """Hide an agent from routing. No safety checks here: use lifecycle.archive_agent."""
        return self._set_status(agent_name, ARCHIVED)

    def reactivate(self, agent_name: str) -> bool:
        return self._set_status(agent_name, ACTIVE)

    def _set_status(self, agent_name: str, status: str) -> bool:
        """True if the status changed."""
        agent = self._index.get(agent_name)
        if agent is None or agent["status"] == status:
            return False
        agent["status"] = status
        self.save()
        return True

    def get_description(self, agent_name: str) -> str:
        """Description given when the agent was created ("" if none)."""
        agent = self._index.get(agent_name)
        return agent.get("description", "") if agent else ""

    def resolve_name(self, agent_name: str) -> str:
        """Return the existing agent whose log file this name maps to, else the name itself.

        Log files are keyed by slug, so "Email to Sarah" and "email to sarah" are the same agent."""
        slug = _slugify(agent_name)
        for name in self.get_agents(include_archived=True):
            if _slugify(name) == slug:
                return name
        return agent_name.strip()

    def clear(self) -> None:
        """Clear the agent roster."""
        self._agents = []
        self._index = {}
        try:
            if self._roster_path.exists():
                self._roster_path.unlink()
            logger.info("Cleared agent roster")
        except Exception as exc:
            logger.warning(f"Failed to clear roster.json: {exc}")


_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
_ROSTER_PATH = _DATA_DIR / "execution_agents" / "roster.json"

_agent_roster = AgentRoster(_ROSTER_PATH)


def get_agent_roster() -> AgentRoster:
    """Get the singleton roster instance."""
    return _agent_roster
