"""Sandbox for every test: temp data folder, no network, fake API keys."""

import httpx
import pytest

from server.config import get_settings
from server.services import triggers
from server.services.execution import agent_cards, log_store, roster
from server.services.gmail import client as gmail_client


def no_network(*args, **kwargs):
    raise RuntimeError("Network is blocked in tests. Mock the call instead.")


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    # 1. Agent logs and the agent roster go to a temp folder, not server/data.
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store.ExecutionAgentLogStore(tmp_path))
    monkeypatch.setattr(roster, "_agent_roster", roster.AgentRoster(tmp_path / "roster.json"))
    monkeypatch.setattr(triggers, "_trigger_service",
                        triggers.TriggerService(triggers.TriggerStore(tmp_path / "triggers.db")))

    # 2. Block the network: OpenRouter (via httpx) and Composio (Gmail).
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(gmail_client, "_get_composio_client", no_network)

    # 3. Fake API keys, so code that checks for a key can still be created.
    settings = get_settings()
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "composio_api_key", "test-key")

    # 4. Cached card history is per process: start every test empty.
    agent_cards.clear_card_cache()
