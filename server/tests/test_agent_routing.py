"""Problems 2 & 3 (agent creation/reuse, roster overload): agent cards, retrieval and rendering.

No LLM and no embedding model: dense retrieval uses a fake encoder. Logs, roster, working memory
and conversation log are real files in the test's temp folder.
"""
import asyncio
import json

import numpy as np
import pytest

from server.agents.interaction_agent import agent as interaction_agent
from server.agents.interaction_agent import tools
from server.agents.execution_agent.batch_manager import PendingExecution
from server.config import get_settings
from server.routes import chat
from server.services.conversation import log as conversation_log_module
from server.services.conversation.summarization import SummaryState, working_memory_log
from server.services.execution import agent_retrieval, get_agent_roster, get_execution_agent_logs
from server.services.execution.agent_cards import agent_document, build_card, render_cards
from server.services.execution.agent_retrieval import DenseRanker, build_query, rank_bm25, select_agents
from server.services.execution.roster import AgentRoster
from server.services.execution.summarization import get_agent_working_memory

AGENTS = {
    "Email to Sarah": "Find Sarah's Q3 report email and draft a reply",
    "Acme Contract": "Check the Acme supply contract renewal date",
    "Flight Booking": "Find the flight confirmation for the Berlin trip",
    "Dentist Reminder": "Set a reminder for the dentist appointment",
    "Newsletter Cleanup": "Unsubscribe from marketing newsletters",
    "Board Update": "Collect numbers for the BrightPath board update",
}


@pytest.fixture
def conversation(monkeypatch, tmp_path):
    """Interaction-agent conversation log and working memory in the temp folder."""
    memory = working_memory_log.WorkingMemoryLog(tmp_path / "poke_working_memory.log")
    monkeypatch.setattr(working_memory_log, "_working_memory_log", memory)
    log = conversation_log_module.ConversationLog(tmp_path / "poke_conversation.log")
    monkeypatch.setattr(conversation_log_module, "_conversation_log", log)
    return log


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "agent_retrieval", "bm25")
    monkeypatch.setattr(s, "agent_retrieval_top_k", 5)
    monkeypatch.setattr(s, "delegation_prompt", "improved")
    return s


def create_agents(agents=AGENTS):
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    for name, request in agents.items():
        roster.add_agent(name)
        logs.record_request(name, request)
        logs.record_agent_response(name, "done")


class FakeEncoder:
    """Bag-of-words vectors over a fixed vocabulary; counts how many texts it embedded."""

    VOCAB = ["sarah", "report", "acme", "contract", "flight", "berlin", "dentist", "newsletter", "board", "reply"]

    def __init__(self):
        self.embedded = 0

    def __call__(self, texts):
        self.embedded += len(texts)
        return np.array([[text.lower().count(word) + 1e-3 for word in self.VOCAB] for text in texts])


# ---------------------------------------------------------------- roster


def test_legacy_roster_file_loads_and_new_format_round_trips(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(["Email to Sarah", "Acme Contract"]))

    roster = AgentRoster(path)
    assert roster.get_agents() == ["Email to Sarah", "Acme Contract"]
    assert roster.get_description("Email to Sarah") == ""

    roster.add_agent("Flight Booking", "Berlin trip flights")
    reloaded = AgentRoster(path)
    assert reloaded.get_agents() == ["Email to Sarah", "Acme Contract", "Flight Booking"]
    assert reloaded.get_description("Flight Booking") == "Berlin trip flights"


def send(agent_name, instructions, description=""):
    """Call the real tool inside an event loop, with execution replaced by a no-op."""

    async def run():
        result = tools.send_message_to_agent(agent_name, instructions, description)
        await asyncio.sleep(0)  # let the scheduled (fake) execution task run
        return result

    return asyncio.run(run())


@pytest.fixture
def no_execution(monkeypatch):
    async def fake_execute(agent_name, instructions, request_id=None):
        return None

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", fake_execute)


def test_description_is_stored_on_creation_and_kept_on_reuse(no_execution):
    first = send("Email to Sarah", "find the Q3 report", "Emails with Sarah about the Q3 report")
    second = send("Email to Sarah", "draft a reply", "something else")

    assert first.payload["new_agent_created"] is True
    assert second.payload["new_agent_created"] is False
    assert get_agent_roster().get_description("Email to Sarah") == "Emails with Sarah about the Q3 report"


def test_exact_name_matching_keeps_the_original_behaviour(no_execution, monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_name_matching", "exact")
    send("Email to Sarah", "find the Q3 report")
    result = send("email to sarah", "draft a reply")

    assert result.payload["new_agent_created"] is True
    assert get_agent_roster().get_agents() == ["Email to Sarah", "email to sarah"]


def test_name_variant_reuses_the_existing_agent_and_log(no_execution, monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_name_matching", "slug")
    send("Email to Sarah", "find the Q3 report")
    result = send("  email to SARAH ", "draft a reply")

    assert result.payload == {"status": "submitted", "agent_name": "Email to Sarah", "new_agent_created": False}
    assert get_agent_roster().get_agents() == ["Email to Sarah"]
    requests = [p for tag, _, p in get_execution_agent_logs().iter_entries("Email to Sarah") if tag == "agent_request"]
    assert requests == ["find the Q3 report", "draft a reply"]


# ---------------------------------------------------------------- agent cards


def test_card_is_built_from_log_roster_and_working_memory():
    logs = get_execution_agent_logs()
    get_agent_roster().add_agent("Email to Sarah", "Emails with Sarah")
    for i in range(7):
        logs.record_request("Email to Sarah", f"task {i}")
    get_agent_working_memory("Email to Sarah").write_summary_state(
        SummaryState(summary_text="Sarah sent the Q3 report.", last_index=3, unsummarized_entries=[])
    )

    card = build_card("Email to Sarah")
    assert card.description == "Emails with Sarah"
    assert card.recent_tasks == [f"task {i}" for i in range(2, 7)]  # last 5
    assert card.summary == "Sarah sent the Q3 report."
    last_timestamp = list(logs.iter_entries("Email to Sarah"))[-1][1]
    assert card.last_used == last_timestamp and card.busy is False


def test_card_without_description_or_summary_uses_first_request():
    get_agent_roster().add_agent("Acme Contract")  # no description (e.g. legacy roster)
    get_execution_agent_logs().record_request("Acme Contract", "Check the Acme renewal date")

    card = build_card("Acme Contract")
    assert card.description == "Check the Acme renewal date"
    assert card.summary == ""
    assert "Acme Contract" in agent_document(card)


def test_busy_status_comes_from_running_executions(monkeypatch):
    pending = {"r1": PendingExecution(request_id="r1", agent_name="Acme Contract", instructions="x", batch_id="b")}
    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "_pending", pending)

    assert tools.busy_agent_names() == {"Acme Contract"}
    assert build_card("Acme Contract", tools.busy_agent_names()).busy is True
    assert build_card("Email to Sarah", tools.busy_agent_names()).busy is False


# ---------------------------------------------------------------- retrieval


def test_query_is_current_message_then_last_five_messages_newest_first(conversation):
    for i in range(7):
        conversation.record_user_message(f"old {i}")
    conversation.record_wait("ignored")
    conversation.record_user_message("reply to her")  # the runtime records the current message first

    assert build_query("reply to her").split("\n") == ["reply to her", "old 6", "old 5", "old 4", "old 3", "old 2"]


def test_bm25_ranks_the_matching_agent_first_and_returns_at_most_k():
    create_agents()
    cards = [build_card(name) for name in AGENTS]

    ranked = rank_bm25("did the acme contract renewal date change?", cards, k=5)
    assert ranked[0].name == "Acme Contract"
    assert len(ranked) == 5


def test_small_roster_is_shown_in_full(conversation, settings):
    create_agents(dict(list(AGENTS.items())[:3]))

    cards, total = select_agents("anything")
    assert [c.name for c in cards] == list(AGENTS)[:3] and total == 3


def test_dense_ranks_by_cosine_and_reuses_cached_embeddings():
    create_agents()
    encoder = FakeEncoder()
    ranker = DenseRanker(encoder)
    cards = [build_card(name) for name in AGENTS]

    assert ranker.rank("berlin flight", cards, k=1)[0].name == "Flight Booking"
    assert encoder.embedded == len(AGENTS) + 1  # every agent once, plus the query

    ranker.rank("sarah report", cards, k=1)
    assert encoder.embedded == len(AGENTS) + 2  # agents cached: only the new query

    get_execution_agent_logs().record_request("Board Update", "board slides")
    cards = [build_card(name) for name in AGENTS]
    ranker.rank("board", cards, k=1)
    assert encoder.embedded == len(AGENTS) + 4  # only the changed agent, plus the query


def test_dense_falls_back_to_bm25_when_sentence_transformers_is_missing(conversation, settings, monkeypatch):
    create_agents()

    def missing(texts):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(missing))
    monkeypatch.setattr(settings, "agent_retrieval", "dense")

    cards, total = select_agents("acme contract renewal")
    assert cards[0].name == "Acme Contract" and total == len(AGENTS)


# ---------------------------------------------------------------- prompt


def test_retrieval_off_renders_the_original_roster(conversation, monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_retrieval", "off")
    create_agents()

    content = interaction_agent.prepare_message_with_history("hi", "")[0]["content"]
    names = "\n".join(f'<agent name="{name}" />' for name in AGENTS)
    assert f"<active_agents>\n{names}\n</active_agents>" in content


def test_retrieval_shows_only_selected_agents_with_details(conversation, settings):
    create_agents()

    content = interaction_agent.prepare_message_with_history("acme contract renewal", "")[0]["content"]
    assert f'<active_agents shown="5" total="{len(AGENTS)}">' in content
    assert content.count("<agent name=") == 5
    assert '<agent name="Acme Contract" status="idle"' in content
    assert "recent tasks:\n- Check the Acme supply contract renewal date" in content


def test_prompt_and_tool_schema_follow_the_delegation_setting(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "delegation_prompt", "original")
    assert interaction_agent.build_system_prompt() == interaction_agent.SYSTEM_PROMPT
    assert "agent_description" not in json.dumps(tools.get_tool_schemas())

    monkeypatch.setattr(s, "delegation_prompt", "improved")
    assert "<active_agents>" in interaction_agent.build_system_prompt()
    assert "agent_description" in json.dumps(tools.get_tool_schemas())
    assert "agent_description" not in json.dumps(tools.TOOL_SCHEMAS)  # original schema untouched


def test_clear_history_clears_roster_and_embedding_cache(conversation, monkeypatch):
    create_agents()
    encoder = FakeEncoder()
    ranker = DenseRanker(encoder)
    ranker.rank("acme", [build_card(name) for name in AGENTS], k=1)
    monkeypatch.setattr(agent_retrieval, "_dense_ranker", ranker)

    class NoTriggers:
        def clear_all(self):
            pass

    monkeypatch.setattr(chat, "get_trigger_service", lambda: NoTriggers())
    chat.clear_history()

    assert get_agent_roster().get_agents() == []
    assert ranker._cache == {}
    assert render_cards([]) == "None"
