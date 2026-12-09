"""Agent roster: the name and short description of every execution agent."""

import json
import fcntl
import time
from pathlib import Path

from ...logging_config import logger
from .log_store import _slugify


class AgentRoster:
    """Stores [{"name": ..., "description": ...}] in a JSON file.

    Older roster files (a plain list of names) still load; their description is empty."""

    def __init__(self, roster_path: Path):
        self._roster_path = roster_path
        self._agents: list[dict] = []
        self.load()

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
            except Exception as exc:
                logger.warning(f"Failed to load roster.json: {exc}")
                self._agents = []
        else:
            self._agents = []
            self.save()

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
        """Add an agent to the roster if not already present."""
        if agent_name not in self.get_agents():
            self._agents.append({"name": agent_name, "description": description.strip()})
            self.save()

    def get_agents(self) -> list[str]:
        """Get list of all agent names."""
        return [agent["name"] for agent in self._agents]

    def get_description(self, agent_name: str) -> str:
        """Description given when the agent was created ("" if none)."""
        for agent in self._agents:
            if agent["name"] == agent_name:
                return agent.get("description", "")
        return ""

    def resolve_name(self, agent_name: str) -> str:
        """Return the existing agent whose log file this name maps to, else the name itself.

        Log files are keyed by slug, so "Email to Sarah" and "email to sarah" are the same agent."""
        slug = _slugify(agent_name)
        for name in self.get_agents():
            if _slugify(name) == slug:
                return name
        return agent_name.strip()

    def clear(self) -> None:
        """Clear the agent roster."""
        self._agents = []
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
