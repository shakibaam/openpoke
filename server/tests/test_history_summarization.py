"""Problem 1 (summarization): old execution-agent history is folded into a summary.

Only the LLM call is faked. Logging, working memory, summarization and prompt building are real.
Tests are synchronous, so no event loop is running while entries are written and the
background scheduler never starts: summarization only runs when a test calls it.
"""
import asyncio

import pytest

from server.agents.execution_agent.agent import ExecutionAgent
from server.config import get_settings
from server.openrouter_client import OpenRouterError
from server.services.conversation import log as conversation_log_module
from server.services.conversation.summarization import prompt_builder, summarizer, working_memory_log
from server.services.execution import get_agent_roster, get_execution_agent_logs
from server.services.execution.summarization import (
    EXECUTION_SUMMARY_PROMPT,
    get_agent_working_memory,
    summarize_agent,
)

AGENT = "Email to Sarah"


def write_entries(count, start=0, agent=AGENT):
    """Write log entries ENTRY-<start>..ENTRY-<start+count-1>.

    Every 8 entries form one request: 1 request, 3 x (action + tool response), 1 response.
    The ENTRY number equals the entry's index in the log.
    The agent is registered first, as send_message_to_agent does: only roster agents are summarized.
    """
    get_agent_roster().add_agent(agent)
    logs = get_execution_agent_logs()
    for i in range(start, start + count):
        position = i % 8
        if position == 0:
            logs.record_request(agent, f"ENTRY-{i:04d} send Sarah the report")
        elif position == 7:
            logs.record_agent_response(agent, f"ENTRY-{i:04d} done")
        elif position % 2 == 1:
            logs.record_action(agent, f"ENTRY-{i:04d} calling task_email_search")
        else:
            logs.record_tool_response(agent, "task_email_search", f"ENTRY-{i:04d} found 1 email")


def summarize(agent=AGENT):
    return asyncio.run(summarize_agent(agent))


def history(agent=AGENT):
    prompt = ExecutionAgent(agent).build_system_prompt_with_history()
    return prompt.split("# Execution History\n\n", 1)[1]


@pytest.fixture
def llm_calls(monkeypatch):
    """Replace only the LLM call; each call returns SUMMARY-1, SUMMARY-2, ..."""
    calls = []

    async def fake_llm(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": f"SUMMARY-{len(calls)}"}}]}

    monkeypatch.setattr(summarizer, "request_chat_completion", fake_llm)
    return calls


def test_no_summary_below_threshold(llm_calls):
    write_entries(47)  # one below 40 + 8

    assert summarize() is False
    assert llm_calls == []
    state = get_agent_working_memory(AGENT).load_summary_state()
    assert state.summary_text == ""
    assert state.last_index == -1
    # Without a summary, the prompt holds the same lines as the full log.
    assert history() == get_execution_agent_logs().load_transcript(AGENT)


def test_oldest_40_entries_are_summarized_at_threshold(llm_calls):
    write_entries(48)  # exactly 40 + 8

    assert summarize() is True
    assert len(llm_calls) == 1
    assert llm_calls[0]["system"] == EXECUTION_SUMMARY_PROMPT
    sent = llm_calls[0]["messages"][0]["content"]
    assert all(f"ENTRY-{i:04d}" in sent for i in range(0, 40))  # oldest 40 sent
    assert not any(f"ENTRY-{i:04d}" in sent for i in range(40, 48))  # newest 8 not sent

    state = get_agent_working_memory(AGENT).load_summary_state()
    assert state.summary_text == "SUMMARY-1"
    assert state.last_index == 39
    newest_8 = [payload for _, _, payload in get_execution_agent_logs().iter_entries(AGENT)][40:]
    assert [e.payload for e in state.unsummarized_entries] == newest_8


def test_recent_entries_are_unchanged_in_prompt(llm_calls):
    write_entries(48)
    summarize()

    lines = history().split("\n")
    full_log = get_execution_agent_logs().load_transcript(AGENT).split("\n")
    assert lines[0] == "<conversation_summary>SUMMARY-1</conversation_summary>"
    assert lines[1:] == full_log[40:]  # newest 8 entries, identical to the log
    assert "ENTRY-0039" not in history()  # summarized entries are not repeated


def test_next_summary_merges_previous_summary_and_new_entries(llm_calls):
    write_entries(48)
    summarize()  # SUMMARY-1 covers entries 0-39
    write_entries(40, start=48)  # unsummarized: 40-87, again 40 + 8

    assert summarize() is True
    assert len(llm_calls) == 2
    sent = llm_calls[1]["messages"][0]["content"]
    assert "SUMMARY-1" in sent  # previous summary is passed in
    assert all(f"ENTRY-{i:04d}" in sent for i in range(40, 80))  # next 40 entries
    assert "ENTRY-0039" not in sent  # already summarized
    assert "ENTRY-0080" not in sent  # newest 8 stay raw

    state = get_agent_working_memory(AGENT).load_summary_state()
    assert state.summary_text == "SUMMARY-2"
    assert state.last_index == 79
    lines = history().split("\n")
    assert lines[0] == "<conversation_summary>SUMMARY-2</conversation_summary>"
    assert lines[1:] == get_execution_agent_logs().load_transcript(AGENT).split("\n")[80:]


def test_summarizing_one_agent_does_not_affect_another(llm_calls):
    OTHER = "Email to Bob"
    write_entries(48)
    write_entries(48, agent=OTHER)
    other_before = history(OTHER)

    summarize(AGENT)

    assert history(AGENT).startswith("<conversation_summary>SUMMARY-1</conversation_summary>")
    other_state = get_agent_working_memory(OTHER).load_summary_state()
    assert other_state.summary_text == ""
    assert other_state.last_index == -1
    assert history(OTHER) == other_before == get_execution_agent_logs().load_transcript(OTHER)


def test_recording_entries_triggers_summarization_in_background(llm_calls):
    async def scenario():
        write_entries(48)  # an event loop is running now, so each entry schedules summarization
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*background)  # wait for the background worker to finish

    asyncio.run(scenario())  # note: summarize_agent() is never called directly

    assert len(llm_calls) == 1
    state = get_agent_working_memory(AGENT).load_summary_state()
    assert state.summary_text == "SUMMARY-1"
    assert state.last_index == 39


def test_llm_failure_keeps_previous_summary_and_history(llm_calls, monkeypatch):
    write_entries(48)
    summarize()  # SUMMARY-1 covers entries 0-39
    write_entries(40, start=48)  # enough for a second summary
    history_before = history()
    log_before = get_execution_agent_logs().load_transcript(AGENT)

    async def failing_llm(**kwargs):
        raise OpenRouterError("OpenRouter is down")

    monkeypatch.setattr(summarizer, "request_chat_completion", failing_llm)
    with pytest.raises(OpenRouterError):
        summarize()

    state = get_agent_working_memory(AGENT).load_summary_state()
    assert state.summary_text == "SUMMARY-1"
    assert state.last_index == 39
    assert history() == history_before  # summary + entries 40-87, unchanged
    assert get_execution_agent_logs().load_transcript(AGENT) == log_before


def test_interaction_agent_summarization_still_works(llm_calls, monkeypatch, tmp_path):
    # Point the interaction agent's global log and working memory to the temp folder.
    memory = working_memory_log.WorkingMemoryLog(tmp_path / "poke_working_memory.log")
    monkeypatch.setattr(working_memory_log, "_working_memory_log", memory)
    conversation = conversation_log_module.ConversationLog(tmp_path / "poke_conversation.log")
    monkeypatch.setattr(conversation_log_module, "_conversation_log", conversation)

    for i in range(55):  # 110 entries = default threshold 100 + tail 10
        conversation.record_user_message(f"MSG-{2 * i:03d} hi")
        conversation.record_reply(f"MSG-{2 * i + 1:03d} hello")

    assert asyncio.run(summarizer.summarize_conversation()) is True  # called with no arguments

    assert llm_calls[0]["system"] == prompt_builder._SYSTEM_PROMPT  # original prompt
    sent = llm_calls[0]["messages"][0]["content"]
    assert "MSG-099" in sent and "MSG-100" not in sent
    state = memory.load_summary_state()
    assert state.summary_text == "SUMMARY-1"
    assert state.last_index == 99
    assert len(state.unsummarized_entries) == 10


def test_history_written_before_summarization_was_enabled_stays_in_prompt(llm_calls, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "execution_summary_threshold", 0)  # summarization off
    write_entries(16)  # 2 old requests, not copied to working memory

    monkeypatch.setattr(settings, "execution_summary_threshold", 40)  # summarization on
    assert history() == get_execution_agent_logs().load_transcript(AGENT)  # no memory yet: full log

    write_entries(8, start=16)  # 1 new request after enabling
    assert "ENTRY-0023" in history()  # new entries are in the prompt
    assert "ENTRY-0000" in history()  # old entries should still be in the prompt


def test_disable_and_reenable_after_a_summary_exists(llm_calls, monkeypatch):
    settings = get_settings()
    write_entries(48)
    summarize()  # SUMMARY-1 covers entries 0-39

    monkeypatch.setattr(settings, "execution_summary_threshold", 0)  # summarization off
    write_entries(16, start=48)  # not copied to working memory
    assert history() == get_execution_agent_logs().load_transcript(AGENT)  # off: full log, no summary

    monkeypatch.setattr(settings, "execution_summary_threshold", 40)  # summarization on again
    write_entries(8, start=64)
    lines = history().split("\n")
    full_log = get_execution_agent_logs().load_transcript(AGENT).split("\n")
    assert lines[0] == "<conversation_summary>SUMMARY-1</conversation_summary>"
    assert lines[1:] == full_log[40:]  # entries 40-71, including those written while off
