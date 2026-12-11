"""AgentCard history cache: rebuilt only when an agent's .log or .memory file changes.

No LLM and no embedding model (fake encoder). Every test compares against reading the files directly
(cached=False), which is the behaviour before the cache.
"""
import asyncio
import os
from collections import Counter
from functools import partial

import numpy as np
import pytest

from server.agents.execution_agent import batch_manager
from server.config import get_settings
from server.routes import chat
from server.services.conversation import log as conversation_log_module
from server.services.conversation.summarization import SummaryState
from server.services.execution import agent_cards, agent_retrieval, get_agent_roster, get_execution_agent_logs
from server.services.execution.agent_cards import build_card, build_cards
from server.services.execution.agent_retrieval import DenseRanker, select_agents
from server.services.execution.summarization import get_agent_working_memory

VOCAB = ["sarah", "report", "acme", "contract", "flight", "berlin", "dentist", "newsletter", "invoice", "hotel"]


def fake_encode(texts):
    return np.array([[text.lower().count(word) for word in VOCAB] + [0.1] for text in texts], dtype=float)


AGENTS = {
    "Email to Sarah": "find sarah's report",
    "Acme Contract": "check the acme contract",
    "Flight Booking": "book the berlin flight",
    "Dentist Reminder": "dentist appointment reminder",
    "Hotel Invoice": "find the hotel invoice",
}


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "agent_retrieval", "dense_threshold")
    monkeypatch.setattr(settings, "agent_retrieval_top_k", 5)
    monkeypatch.setattr(settings, "agent_retrieval_threshold", 0.3)
    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(fake_encode))
    monkeypatch.setattr(conversation_log_module, "_conversation_log",
                        conversation_log_module.ConversationLog(tmp_path / "conversation.log"))
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())


@pytest.fixture
def reads(monkeypatch):
    """Counts full history reads (cache misses) per agent."""
    counter = Counter()
    original = agent_cards._read_history

    def counting(name):
        counter[name] += 1
        return original(name)

    monkeypatch.setattr(agent_cards, "_read_history", counting)
    return counter


def create(agents=AGENTS):
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    for name, request in agents.items():
        roster.add_agent(name)
        logs.record_request(name, request)
        logs.record_agent_response(name, "done")


def log_path(name):
    return get_execution_agent_logs()._log_path(name)


def memory_path(name):
    return log_path(name).with_suffix(".memory")


def assert_same_as_uncached(names):
    assert build_cards(names) == build_cards(names, cached=False)


# ---------------------------------------------------------------- hits and invalidation


def test_unchanged_files_are_a_cache_hit(reads):
    create()
    first = build_cards(list(AGENTS))
    second = build_cards(list(AGENTS))
    assert first == second
    assert sum(reads.values()) == len(AGENTS)  # read once, then served from cache


def test_appending_to_the_log_rebuilds_only_that_agent(reads):
    create()
    build_cards(list(AGENTS))
    get_execution_agent_logs().record_request("Acme Contract", "renew the acme contract")
    card = build_card("Acme Contract")
    assert card.recent_tasks[-1] == "renew the acme contract"
    build_cards(list(AGENTS))
    assert reads["Acme Contract"] == 2 and reads["Email to Sarah"] == 1
    assert_same_as_uncached(list(AGENTS))


def test_summarization_rewrite_of_memory_rebuilds(reads):
    create()
    build_card("Acme Contract")
    memory = get_agent_working_memory("Acme Contract")
    memory.write_summary_state(SummaryState(summary_text="- Acme renewal due June 1", last_index=1,
                                            updated_at=None, unsummarized_entries=[]))
    assert build_card("Acme Contract").summary == "- Acme renewal due June 1"
    assert reads["Acme Contract"] == 2
    assert_same_as_uncached(["Acme Contract"])


def test_missing_then_created_log(reads):
    get_agent_roster().add_agent("New Agent")
    assert not log_path("New Agent").exists()
    empty = build_card("New Agent")
    assert empty.recent_tasks == [] and empty.last_used == ""
    get_execution_agent_logs().record_request("New Agent", "first task")
    assert build_card("New Agent").recent_tasks == ["first task"]
    assert_same_as_uncached(["New Agent"])


def test_deleted_log_and_memory(reads):
    create()
    build_card("Acme Contract")
    log_path("Acme Contract").unlink()
    card = build_card("Acme Contract")
    assert card.recent_tasks == [] and card.last_used == ""
    memory_path("Acme Contract").unlink()
    build_card("Acme Contract")
    assert_same_as_uncached(["Acme Contract"])


def test_replaced_log_with_same_size_and_mtime(reads):
    """A replaced file (new inode) is detected even if size and mtime are identical."""
    create()
    path = log_path("Acme Contract")
    build_card("Acme Contract")
    original = path.read_text()
    replacement = original.replace("check the acme contract", "check the acme CONTRACT")
    assert len(replacement) == len(original)
    stat = path.stat()
    tmp = path.with_suffix(".new")
    tmp.write_text(replacement)
    os.utime(tmp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(tmp, path)
    assert build_card("Acme Contract").recent_tasks == ["check the acme CONTRACT"]
    assert_same_as_uncached(["Acme Contract"])


# ---------------------------------------------------------------- dynamic metadata (no rebuild)


def test_description_change_needs_no_rebuild(reads):
    create()
    assert build_card("Acme Contract").description == "check the acme contract"  # falls back to first request
    roster = get_agent_roster()
    for agent in roster._agents:
        if agent["name"] == "Acme Contract":
            agent["description"] = "Acme supply contract"
    assert build_card("Acme Contract").description == "Acme supply contract"
    assert reads["Acme Contract"] == 1
    assert_same_as_uncached(["Acme Contract"])


def test_creation_archive_and_reactivation(reads):
    create()
    build_cards(get_agent_roster().get_agents(include_archived=True))
    create({"Newsletter Cleanup": "unsubscribe from newsletter"})
    build_cards(get_agent_roster().get_agents(include_archived=True))
    assert reads["Newsletter Cleanup"] == 1 and reads["Email to Sarah"] == 1  # only the new agent was read

    roster = get_agent_roster()
    roster.archive("Acme Contract")
    assert build_card("Acme Contract").archived is True
    roster.reactivate("Acme Contract")
    assert build_card("Acme Contract").archived is False
    assert reads["Acme Contract"] == 1
    assert_same_as_uncached(roster.get_agents(include_archived=True))


def test_busy_idle_needs_no_rebuild(reads):
    create()
    build_card("Acme Contract")
    batch_manager.mark_agent_busy("Acme Contract")
    assert build_card("Acme Contract", batch_manager.busy_agent_names()).busy is True
    batch_manager.mark_agent_idle("Acme Contract")
    assert build_card("Acme Contract", batch_manager.busy_agent_names()).busy is False
    assert reads["Acme Contract"] == 1


# ---------------------------------------------------------------- clearing and races


def test_clear_retrieval_cache_empties_card_cache(reads):
    create()
    build_cards(list(AGENTS))
    agent_retrieval.clear_retrieval_cache()
    assert agent_cards._history_cache == {}
    build_cards(list(AGENTS))
    assert reads["Acme Contract"] == 2


def test_clear_history_then_same_name_shows_new_content(monkeypatch, tmp_path):
    from server.services.conversation.summarization import working_memory_log

    monkeypatch.setattr(working_memory_log, "_working_memory_log",
                        working_memory_log.WorkingMemoryLog(tmp_path / "poke_working_memory.log"))
    create()
    build_cards(list(AGENTS))
    chat.clear_history()
    assert agent_cards._history_cache == {}
    create({"Acme Contract": "a different acme task"})
    assert build_card("Acme Contract").recent_tasks == ["a different acme task"]


def test_write_during_card_construction_is_picked_up_next_time(monkeypatch):
    create()
    original = agent_cards._read_history
    calls = []

    def read_then_write(name):
        history = original(name)
        if not calls:  # a log write lands after the read, while the card is being built
            calls.append(name)
            get_execution_agent_logs().record_request(name, "written during the read")
        return history

    monkeypatch.setattr(agent_cards, "_read_history", read_then_write)
    assert "written during the read" not in build_card("Acme Contract").recent_tasks
    assert build_card("Acme Contract").recent_tasks[-1] == "written during the read"
    assert len(calls) == 1


# ---------------------------------------------------------------- cached == uncached end to end


def test_cached_and_uncached_give_identical_cards_scores_and_selection(monkeypatch):
    create()
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    queries = ["sarah report", "acme contract renewal", "berlin hotel invoice", "dentist", "something else"]

    def snapshot():
        names = roster.get_agents(include_archived=True)
        cached, uncached = build_cards(names), build_cards(names, cached=False)
        assert cached == uncached
        out = []
        for query in queries:
            a = DenseRanker(fake_encode).rank_with_scores(query, cached, 5, 0.3)
            b = DenseRanker(fake_encode).rank_with_scores(query, uncached, 5, 0.3)
            assert [c.name for c, _ in a] == [c.name for c, _ in b]
            np.testing.assert_allclose([s for _, s in a], [s for _, s in b], atol=1e-9)

            selected, total = select_agents(query)
            monkeypatch.setattr(agent_retrieval, "build_cards", partial(build_cards, cached=False))
            selected_uncached, total_uncached = select_agents(query)
            monkeypatch.setattr(agent_retrieval, "build_cards", build_cards)
            assert selected == selected_uncached and total == total_uncached
            out.append([c.name for c in selected])
        return out

    snapshot()
    logs.record_request("Flight Booking", "berlin hotel invoice as well")
    roster.archive("Email to Sarah")
    get_agent_working_memory("Dentist Reminder").write_summary_state(
        SummaryState(summary_text="- dentist on Friday", last_index=0, updated_at=None, unsummarized_entries=[]))
    batch_manager.mark_agent_busy("Acme Contract")
    after = snapshot()
    assert "Email to Sarah" in after[0]  # archived agents stay searchable
