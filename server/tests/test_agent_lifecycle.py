"""Step 2: archive and reactivate execution agents; never archive busy agents or agents with live triggers.

No LLM: logs, roster, working memory and triggers are real files in the test's temp folder
(see conftest.py); execution is replaced by a no-op.
"""
import asyncio
import json
from collections import Counter

import pytest

from server.agents.execution_agent import batch_manager
from server.agents.interaction_agent import agent as interaction_agent
from server.agents.interaction_agent import tools
from server.config import get_settings
from server.services.execution import get_agent_roster, get_execution_agent_logs, lifecycle
from server.services.execution.agent_retrieval import select_agents
from server.services.execution.roster import AgentRoster
from server.services.execution.summarization import get_agent_working_memory
from server.services.triggers import get_trigger_service


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())

    async def no_execution(agent_name, instructions, request_id=None):
        return None

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", no_execution)


def finished_agent(name, description=""):
    """An agent whose one execution finished normally."""
    get_agent_roster().add_agent(name, description)
    logs = get_execution_agent_logs()
    logs.record_request(name, f"task for {name}")
    logs.record_agent_response(name, "done")


def send(agent_name, instructions):
    async def run():
        result = tools.send_message_to_agent(agent_name, instructions)
        await asyncio.sleep(0)
        return result

    return asyncio.run(run())


# ---------------------------------------------------------------- roster


def test_old_roster_files_load_as_active(tmp_path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(["Email to Sarah"]))
    previous_format = tmp_path / "previous.json"
    previous_format.write_text(json.dumps([{"name": "Acme Contract", "description": "Acme renewal"}]))

    assert AgentRoster(legacy).get_status("Email to Sarah") == "active"
    roster = AgentRoster(previous_format)
    assert roster.get_agents() == ["Acme Contract"]
    assert roster.get_description("Acme Contract") == "Acme renewal"


def test_archive_and_reactivate_round_trip(tmp_path):
    path = tmp_path / "roster.json"
    roster = AgentRoster(path)
    roster.add_agent("Email to Sarah", "Q3 report emails")
    roster.add_agent("Acme Contract")

    assert roster.archive("Email to Sarah") is True
    assert roster.archive("Email to Sarah") is False  # already archived
    reloaded = AgentRoster(path)
    assert reloaded.get_agents() == ["Acme Contract"]
    assert reloaded.get_agents(include_archived=True) == ["Email to Sarah", "Acme Contract"]
    assert reloaded.is_archived("Email to Sarah")
    assert reloaded.get_description("Email to Sarah") == "Q3 report emails"

    assert reloaded.reactivate("Email to Sarah") is True
    assert AgentRoster(path).get_agents() == ["Email to Sarah", "Acme Contract"]
    assert reloaded.get_status("Unknown") is None


def test_archived_names_count_for_duplicates_and_name_resolution():
    roster = get_agent_roster()
    roster.add_agent("Email to Sarah", "Q3 report emails")
    roster.archive("Email to Sarah")

    roster.add_agent("Email to Sarah", "something else")
    assert roster.get_agents(include_archived=True) == ["Email to Sarah"]
    assert roster.get_description("Email to Sarah") == "Q3 report emails"
    assert roster.resolve_name("email to sarah ") == "Email to Sarah"


def test_archiving_keeps_log_and_working_memory_files(tmp_path):
    finished_agent("Email to Sarah")
    get_agent_working_memory("Email to Sarah").append_entry("agent_request", "task", "2026-12-09 10:00:00")
    files = [path for path in tmp_path.iterdir() if path.suffix in {".log", ".memory"}]
    assert {path.suffix for path in files} == {".log", ".memory"}
    before = {path.name: path.read_bytes() for path in files}

    assert lifecycle.archive_agent("Email to Sarah") is True
    assert {path.name: path.read_bytes() for path in files} == before


# ---------------------------------------------------------------- routing


def test_archived_agents_are_hidden_from_routing(monkeypatch):
    for name in ["Email to Sarah", "Acme Contract", "Flight Booking"]:
        finished_agent(name)
    lifecycle.archive_agent("Acme Contract")

    settings = get_settings()
    monkeypatch.setattr(settings, "agent_retrieval", "off")
    section = interaction_agent._render_active_agents_section("acme")
    assert "Acme Contract" not in section and "Email to Sarah" in section

    monkeypatch.setattr(settings, "agent_retrieval", "bm25")
    cards, total = select_agents("acme contract")
    assert "Acme Contract" not in [card.name for card in cards] and total == 2


def test_sending_to_an_archived_agent_reactivates_it_as_reuse():
    finished_agent("Email to Sarah", "Q3 report emails")
    lifecycle.archive_agent("Email to Sarah")

    result = send("Email to Sarah", "draft a reply")

    assert result.payload["new_agent_created"] is False
    assert result.payload["reactivated"] is True
    roster = get_agent_roster()
    assert roster.get_agents() == ["Email to Sarah"]
    assert roster.get_description("Email to Sarah") == "Q3 report emails"
    requests = [p for tag, _, p in get_execution_agent_logs().iter_entries("Email to Sarah") if tag == "agent_request"]
    assert requests == ["task for Email to Sarah", "draft a reply"]  # same log, continued


def test_reactivation_through_slug_matching(monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_name_matching", "slug")
    finished_agent("Email to Sarah")
    lifecycle.archive_agent("Email to Sarah")

    result = send("email to sarah", "draft a reply")
    assert result.payload["agent_name"] == "Email to Sarah" and result.payload["reactivated"] is True


def test_reusing_an_active_agent_has_no_reactivated_flag():
    finished_agent("Email to Sarah")
    assert "reactivated" not in send("Email to Sarah", "draft a reply").payload


# ---------------------------------------------------------------- eligibility


def test_a_finished_idle_agent_without_triggers_can_be_archived():
    finished_agent("Email to Sarah")
    assert lifecycle.archive_blockers("Email to Sarah") == []


def test_busy_agents_are_not_archived():
    finished_agent("Email to Sarah")
    batch_manager.mark_agent_busy("Email to Sarah")
    assert lifecycle.archive_agent("Email to Sarah") is False
    assert "execution submitted or running" in lifecycle.archive_blockers("Email to Sarah")

    batch_manager.mark_agent_idle("Email to Sarah")
    assert lifecycle.archive_agent("Email to Sarah") is True


@pytest.mark.parametrize("status, blocked", [("active", True), ("paused", True), ("completed", False)])
def test_active_and_paused_triggers_block_archiving(status, blocked):
    finished_agent("Dentist Reminder")
    get_trigger_service().create_trigger(agent_name="Dentist Reminder", payload="remind me",
                                         start_time="2030-01-01T09:00:00", status=status)
    assert lifecycle.can_archive("Dentist Reminder") is not blocked


def test_unknown_and_archived_agents_are_not_archived_again():
    assert lifecycle.archive_blockers("Nobody") == ["not in roster"]
    finished_agent("Email to Sarah")
    lifecycle.archive_agent("Email to Sarah")
    assert lifecycle.archive_agent("Email to Sarah") is False
