"""Demo support: env-configurable summarization, Gmail read-only mode, retrieval logging, inspection script.

No LLM, no Gmail and no embedding model: dense retrieval uses a fake encoder.
"""
import logging

import numpy as np
import pytest

from server.agents.execution_agent.tools import gmail as gmail_tools
from server.agents.execution_agent.tools import get_tool_registry, get_tool_schemas
from server.config import get_settings
from server.services.execution import agent_retrieval, get_agent_roster, get_execution_agent_logs
from server.services.execution.agent_retrieval import DenseRanker, select_agents
from server.services.gmail import client as gmail_client

WRITE_TOOLS = {"gmail_create_draft", "gmail_execute_draft", "gmail_delete_draft",
               "gmail_forward_email", "gmail_reply_to_thread"}


def _tool_names(schemas):
    return {schema["function"]["name"] for schema in schemas}


def test_defaults_are_unchanged_without_demo_env():
    """Run pytest in a shell without demo.env: the app then uses the original values."""
    s = get_settings()
    assert (s.execution_summary_threshold, s.execution_summary_tail_size, s.gmail_read_only) == (40, 8, False)
    assert (s.agent_retrieval, s.max_active_agents) == ("off", 0)


def test_summary_thresholds_can_be_set_from_the_environment(monkeypatch):
    from server import config

    monkeypatch.setenv("EXECUTION_SUMMARY_THRESHOLD", "6")
    monkeypatch.setenv("EXECUTION_SUMMARY_TAIL_SIZE", "2")
    assert config._env_int("EXECUTION_SUMMARY_THRESHOLD", 40) == 6
    assert config._env_int("EXECUTION_SUMMARY_TAIL_SIZE", 8) == 2
    monkeypatch.setenv("EXECUTION_SUMMARY_THRESHOLD", "not a number")
    assert config._env_int("EXECUTION_SUMMARY_THRESHOLD", 40) == 40


def test_all_gmail_tools_are_available_by_default(monkeypatch):
    monkeypatch.setattr(get_settings(), "gmail_read_only", False)
    assert WRITE_TOOLS <= _tool_names(get_tool_schemas())
    assert WRITE_TOOLS <= set(get_tool_registry("agent"))


def test_read_only_mode_hides_gmail_write_tools(monkeypatch):
    monkeypatch.setattr(get_settings(), "gmail_read_only", True)
    names, registry = _tool_names(get_tool_schemas()), get_tool_registry("agent")
    assert not WRITE_TOOLS & names and not WRITE_TOOLS & set(registry)
    assert {"gmail_list_drafts", "gmail_search_people", "task_email_search"} <= names
    assert names == set(registry)  # every tool shown to the model can be executed, and nothing else


def test_read_only_mode_blocks_write_actions_in_the_gmail_client(monkeypatch):
    monkeypatch.setattr(get_settings(), "gmail_read_only", True)
    monkeypatch.setattr(gmail_client, "_get_composio_client", lambda *a, **k: pytest.fail("must not reach Composio"))
    for action in ["GMAIL_SEND_DRAFT", "GMAIL_CREATE_EMAIL_DRAFT", "GMAIL_REPLY_TO_THREAD",
                   "GMAIL_FORWARD_MESSAGE", "GMAIL_DELETE_DRAFT", "GMAIL_SEND_EMAIL"]:
        with pytest.raises(RuntimeError, match="read-only"):
            gmail_client.execute_gmail_tool(action, "user")


def test_read_only_mode_still_allows_read_actions(monkeypatch):
    monkeypatch.setattr(get_settings(), "gmail_read_only", True)
    calls = []

    class FakeTools:
        def execute(self, name, user_id, arguments):
            calls.append(name)
            return {"successful": True, "data": {}}

    class FakeClient:
        client = type("C", (), {"tools": FakeTools()})()

    monkeypatch.setattr(gmail_client, "_get_composio_client", lambda *a, **k: FakeClient())
    gmail_client.execute_gmail_tool("GMAIL_FETCH_EMAILS", "user")
    assert calls == ["GMAIL_FETCH_EMAILS"]


def test_retrieval_log_lists_shown_agents_with_status_and_score(monkeypatch, caplog):
    s = get_settings()
    monkeypatch.setattr(s, "agent_retrieval", "dense_threshold")
    monkeypatch.setattr(s, "agent_retrieval_threshold", 0.7)  # Taxes scores 0.6
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    for name, request in [("Flights", "secret flight request"), ("Taxes", "secret tax request")]:
        roster.add_agent(name)
        logs.record_request(name, request)
    roster.archive("Taxes")

    def encode(texts):  # "flight" texts point one way, everything else the other
        return np.array([[1.0, 0.0] if "flight" in t.lower() else [0.6, 0.8] for t in texts])

    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(encode))
    with caplog.at_level(logging.INFO, logger="openpoke.server"):
        cards, total = select_agents("check my flight")
    assert [c.name for c in cards] == ["Flights"] and total == 2
    line = next(r.getMessage() for r in caplog.records if "Agents shown" in r.getMessage())
    assert "1 of 2" in line and "Flights [active, score 1.00]" in line
    assert "secret" not in line and "check my flight" not in line  # names only, no content


def test_inspection_script_is_read_only(capsys):
    from server.demo import inspect_state

    roster, logs = get_agent_roster(), get_execution_agent_logs()
    roster.add_agent("Flights", "Berlin trip flights")
    logs.record_request("Flights", "Find the flight confirmation")
    roster_before = roster._roster_path.read_text()
    log_before = logs._log_path("Flights").read_text()

    inspect_state.show_agents()
    inspect_state.show_log("flights", full=False)  # name variants resolve to the agent
    inspect_state.show_memory("Flights")
    out = capsys.readouterr().out
    assert "Flights" in out and "agent_request" in out and "no summary yet" in out
    assert roster._roster_path.read_text() == roster_before and logs._log_path("Flights").read_text() == log_before
