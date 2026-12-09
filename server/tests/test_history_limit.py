"""Problem 1: an execution agent's history must not grow its prompt without limit."""

import asyncio
import re

from server.agents.execution_agent import runtime
from server.agents.execution_agent.agent import MAX_HISTORY_CHARS, ExecutionAgent
from server.services.execution import get_execution_agent_logs

AGENT = "Email to Sarah"
LIMIT = 40_000  # max characters of history allowed in the prompt (~10k tokens)


def write_fake_requests(count, agent=AGENT):
    """Write `count` past requests to the agent's log, each shaped like a real run."""
    logs = get_execution_agent_logs()
    for i in range(1, count + 1):
        logs.record_request(agent, f"REQUEST-{i:04d} " + "x" * 300)
        for _ in range(3):  # a typical run makes about 3 tool calls
            logs.record_action(agent, "Calling task_email_search with: " + "x" * 200)
            logs.record_tool_response(agent, "task_email_search", "x" * 500)
        logs.record_agent_response(agent, f"RESPONSE-{i:04d} " + "x" * 800)


def history_chars(agent):
    """How many characters the history adds on top of the base system prompt."""
    return len(agent.build_system_prompt_with_history()) - len(agent.build_system_prompt())


def history_section(agent):
    """Only the history part of the prompt (everything after the header)."""
    return agent.build_system_prompt_with_history().split("# Execution History\n\n", 1)[1]


def test_short_history_is_kept_in_full():
    write_fake_requests(3)
    prompt = ExecutionAgent(AGENT).build_system_prompt_with_history()
    for i in (1, 2, 3):
        assert f"REQUEST-{i:04d}" in prompt
        assert f"RESPONSE-{i:04d}" in prompt


def test_history_stays_under_limit_after_250_requests():
    write_fake_requests(250)
    assert history_chars(ExecutionAgent(AGENT)) < LIMIT


def test_newest_request_is_still_in_prompt():
    write_fake_requests(250)
    prompt = ExecutionAgent(AGENT).build_system_prompt_with_history()
    assert "REQUEST-0250" in prompt
    assert "RESPONSE-0250" in prompt


def test_runtime_sends_prompt_under_limit(monkeypatch):
    write_fake_requests(250)
    sent = []

    async def fake_llm(**kwargs):
        sent.append(kwargs)
        return {"choices": [{"message": {"content": "Done."}}]}

    monkeypatch.setattr(runtime, "request_chat_completion", fake_llm)

    agent_runtime = runtime.ExecutionAgentRuntime(AGENT)
    result = asyncio.run(agent_runtime.execute("Draft a reply to Sarah"))

    assert result.success
    base_prompt = agent_runtime.agent.build_system_prompt()
    assert len(sent[0]["system"]) - len(base_prompt) < LIMIT


def test_history_starts_with_a_complete_request():
    write_fake_requests(250)
    lines = history_section(ExecutionAgent(AGENT)).split("\n")
    assert lines[0].endswith("older requests omitted]")
    assert lines[1].startswith("<agent_request")


def test_recent_requests_are_kept_whole_and_in_order():
    write_fake_requests(250)
    history = history_section(ExecutionAgent(AGENT))

    positions = []
    for i in range(246, 251):  # the 5 newest requests
        assert f"REQUEST-{i:04d}" in history
        assert f"RESPONSE-{i:04d}" in history
        positions.append(history.index(f"REQUEST-{i:04d}"))
    assert positions == sorted(positions)

    # Every kept request is complete: 1 request, 3 actions, 3 tool responses, 1 response.
    requests = history.count("<agent_request")
    assert history.count("<agent_action") == 3 * requests
    assert history.count("<tool_response") == 3 * requests
    assert history.count("<agent_response") == requests


def test_oversized_request_is_shortened_to_fit():
    write_fake_requests(5)
    logs = get_execution_agent_logs()
    logs.record_request(AGENT, "REQUEST-0006 reply to Sarah")
    # A 100k-character reply full of '&', which escaping turns into '&amp;' (5x longer).
    logs.record_agent_response(
        AGENT, "RESPONSE-0006 To: sarah@example.com " + "&" * 100_000 + " END-OF-DRAFT"
    )
    history = history_section(ExecutionAgent(AGENT))

    assert len(history) <= MAX_HISTORY_CHARS  # budget holds, including tags and markers
    assert "REQUEST-0006" in history  # the request is kept
    assert "RESPONSE-0006 To: sarah@example.com" in history  # the start of the reply is kept
    assert "[truncated" in history
    assert "END-OF-DRAFT" not in history  # only the end of the reply is lost
    assert "REQUEST-0005" not in history  # older requests make room
    assert history.endswith("</agent_response>")  # the entry's tags are intact
    assert not re.search(r"&(?!amp;|lt;|gt;)", history)  # no half-cut escaped characters
