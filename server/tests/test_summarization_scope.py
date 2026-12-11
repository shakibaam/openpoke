"""Regression: execution history is summarized only for registered execution agents.

Found in live testing: tools write audit logs to the execution log folder under their own names
(task_email_search, gmail-execution-agent). The summarization hook ran on every log write, so those
audit logs were summarized too: wasted LLM calls, and extra in-flight requests (OpenRouter 402).
Now only agents in the roster (active or archived) get a working memory; audit logs keep their .log file.

No LLM: the summarizer call is faked. Thresholds are the defaults (40 + 8).
"""
import asyncio

import pytest

from server.agents.execution_agent.agent import ExecutionAgent
from server.agents.execution_agent.tasks.search_email.schemas import TASK_TOOL_NAME
from server.agents.execution_agent.tools.gmail import _GMAIL_AGENT_NAME
from server.services.conversation.summarization import summarizer
from server.services.execution import get_agent_roster, get_execution_agent_logs
from server.services.execution.summarization import get_agent_working_memory

AGENT = "Berlin Flight Email"
AUDIT_LOGS = [TASK_TOOL_NAME, _GMAIL_AGENT_NAME]  # "task_email_search", "gmail-execution-agent"


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []

    async def fake_llm(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": f"SUMMARY-{len(calls)}"}}]}

    monkeypatch.setattr(summarizer, "request_chat_completion", fake_llm)
    return calls


def write_in_app(names, count=48):
    """Write `count` entries per name while an event loop runs (as in the server), then wait for
    any background summarization to finish."""
    async def scenario():
        logs = get_execution_agent_logs()
        for i in range(count):
            for name in names:
                logs.record_action(name, f"{name} ENTRY-{i:04d}")
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*background)

    asyncio.run(scenario())


def memory_path(name):
    return get_execution_agent_logs()._log_path(name).with_suffix(".memory")


def test_tool_audit_logs_are_never_summarized_and_stay_intact(llm_calls):
    write_in_app(AUDIT_LOGS, count=100)  # far above 40 + 8

    assert llm_calls == []
    for name in AUDIT_LOGS:
        entries = list(get_execution_agent_logs().iter_entries(name))
        assert len(entries) == 100 and entries[-1][2] == f"{name} ENTRY-0099"  # audit log unchanged
        assert not memory_path(name).exists()  # no working memory, no summary


def test_registered_agent_is_summarized_next_to_audit_logs(llm_calls):
    get_agent_roster().add_agent(AGENT)
    write_in_app([AGENT, *AUDIT_LOGS])

    assert len(llm_calls) == 1  # only the agent
    state = get_agent_working_memory(AGENT).load_summary_state()
    assert (state.summary_text, state.last_index) == ("SUMMARY-1", 39)


def test_archived_agent_keeps_being_summarized(llm_calls):
    roster = get_agent_roster()
    roster.add_agent(AGENT)
    roster.archive(AGENT)  # archived agents stay in the roster with their history
    write_in_app([AGENT])

    assert len(llm_calls) == 1
    assert get_agent_working_memory(AGENT).load_summary_state().summary_text == "SUMMARY-1"


def test_reactivated_agent_loads_summary_plus_recent_entries(llm_calls):
    roster = get_agent_roster()
    roster.add_agent(AGENT)
    write_in_app([AGENT])  # SUMMARY-1 covers entries 0-39
    roster.archive(AGENT)
    roster.reactivate(AGENT)

    prompt = ExecutionAgent(AGENT).build_system_prompt_with_history()
    assert "SUMMARY-1" in prompt
    assert f"{AGENT} ENTRY-0040" in prompt and f"{AGENT} ENTRY-0047" in prompt  # raw tail kept
    assert f"{AGENT} ENTRY-0039" not in prompt  # summarized entries are not repeated


def test_name_variant_of_a_registered_agent_is_summarized(llm_calls):
    get_agent_roster().add_agent(AGENT)
    write_in_app(["berlin flight email"])  # same log file (same slug) as the registered agent

    assert len(llm_calls) == 1
    assert get_agent_working_memory(AGENT).load_summary_state().summary_text == "SUMMARY-1"


def test_unregistered_agent_history_still_loads_from_its_log(llm_calls):
    write_in_app(["Not In Roster"], count=10)

    prompt = ExecutionAgent("Not In Roster").build_system_prompt_with_history()
    assert "Not In Roster ENTRY-0000" in prompt and "Not In Roster ENTRY-0009" in prompt
    assert llm_calls == []
