"""Archived agents are offloaded: cached history and working-memory objects are released on archive,
retrieval keeps them searchable through their embeddings without caching them again, and reactivation
reads them back from disk. Results must equal scoring every card read from disk (the reference).

No LLM and no embedding model (fake encoder)."""
from collections import Counter

import numpy as np
import pytest

from server.agents.execution_agent import batch_manager
from server.config import get_settings
from server.services.conversation import log as conversation_log_module
from server.services.conversation.summarization import SummaryState
from server.services.execution import (agent_cards, agent_retrieval, get_agent_roster, get_execution_agent_logs,
                                       lifecycle, summarization)
from server.services.execution.agent_cards import build_cards
from server.services.execution.agent_retrieval import DenseRanker, select_agents
from server.services.execution.summarization import get_agent_working_memory

VOCAB = ["sarah", "report", "acme", "contract", "flight", "berlin", "dentist", "newsletter", "invoice", "hotel"]
THRESHOLD, K = 0.3, 5


def fake_encode(texts):
    return np.array([[text.lower().count(word) for word in VOCAB] + [0.1] for text in texts], dtype=float)


AGENTS = {
    "Email to Sarah": "find sarah's report",
    "Acme Contract": "check the acme contract",
    "Flight Booking": "book the berlin flight",
    "Dentist Reminder": "dentist appointment reminder",
    "Hotel Invoice": "find the hotel invoice",
}
QUERIES = ["sarah report", "acme contract renewal", "berlin hotel invoice", "dentist", "something else"]


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "agent_retrieval", "dense_threshold")
    monkeypatch.setattr(settings, "agent_retrieval_top_k", K)
    monkeypatch.setattr(settings, "agent_retrieval_threshold", THRESHOLD)
    monkeypatch.setattr(settings, "max_active_agents", 0)
    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(fake_encode))
    monkeypatch.setattr(agent_retrieval, "_archived_records", {})
    monkeypatch.setattr(conversation_log_module, "_conversation_log",
                        conversation_log_module.ConversationLog(tmp_path / "conversation.log"))
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    for name, request in AGENTS.items():
        roster.add_agent(name)
        logs.record_request(name, request)
        logs.record_agent_response(name, "done")


@pytest.fixture
def reads(monkeypatch):
    """Full history reads per agent."""
    counter = Counter()
    original = agent_cards._read_history

    def counting(name):
        counter[name] += 1
        return original(name)

    monkeypatch.setattr(agent_cards, "_read_history", counting)
    return counter


def selection(query, busy=frozenset()):
    logged = []
    original = agent_retrieval._log_selection
    agent_retrieval._log_selection = lambda mode, ranked, total: logged.append([(c, s) for c, s in ranked])
    try:
        select_agents(query, set(busy))
    finally:
        agent_retrieval._log_selection = original
    return logged[0]


def reference(query, busy=frozenset()):
    """Before offloading: every card read from disk and scored."""
    cards = build_cards(get_agent_roster().get_agents(include_archived=True), set(busy), cached=False)
    return DenseRanker(fake_encode).rank_with_scores(query, cards, K, THRESHOLD)


def assert_matches_reference(busy=frozenset()):
    for query in QUERIES:
        got, want = selection(query, busy), reference(query, busy)
        assert [c for c, _ in got] == [c for c, _ in want]  # same cards, same order
        np.testing.assert_allclose([s for _, s in got], [s for _, s in want], atol=1e-12)


def memory_key(name):
    return str(get_execution_agent_logs()._log_path(name).with_suffix(".memory"))


def files(name):
    path = get_execution_agent_logs()._log_path(name)
    return path.read_bytes(), path.with_suffix(".memory").read_bytes()


# ---------------------------------------------------------------- archiving releases memory


def test_archiving_releases_history_and_working_memory_but_keeps_files_and_embedding():
    selection("acme contract")
    assert "Acme Contract" in agent_cards._history_cache and memory_key("Acme Contract") in summarization._memories
    vector = agent_retrieval._dense_ranker._cache["Acme Contract"]
    on_disk = files("Acme Contract")

    assert lifecycle.archive_agent("Acme Contract")
    assert "Acme Contract" not in agent_cards._history_cache
    assert memory_key("Acme Contract") not in summarization._memories
    assert agent_retrieval._dense_ranker._cache["Acme Contract"] is vector  # still searchable
    assert files("Acme Contract") == on_disk  # history preserved


def test_make_room_offloads_the_agents_it_archives(monkeypatch):
    selection("anything")
    monkeypatch.setattr(get_settings(), "max_active_agents", 3)
    archived = lifecycle.make_room("New Agent")
    assert len(archived) == 3
    for name in archived:
        assert name not in agent_cards._history_cache and memory_key(name) not in summarization._memories


def test_working_memory_kept_while_summarization_is_running(monkeypatch):
    selection("acme contract")
    monkeypatch.setattr(summarization, "_running", {"acme contract"})  # a name variant of the same agent
    assert lifecycle.archive_agent("Acme Contract")
    assert memory_key("Acme Contract") in summarization._memories  # the worker still holds it
    assert "Acme Contract" not in agent_cards._history_cache


# ---------------------------------------------------------------- retrieval after offloading


def test_retrieval_does_not_repopulate_and_reads_archived_files_only_once(reads):
    for name in ["Email to Sarah", "Acme Contract", "Flight Booking"]:
        lifecycle.archive_agent(name)
    selection("dentist")       # first look after archiving: archived agents are read once, not cached
    reads.clear()
    selection("dentist")
    selection("something else")
    assert sum(reads.values()) == 0
    for name in ["Email to Sarah", "Acme Contract", "Flight Booking"]:
        assert name not in agent_cards._history_cache and memory_key(name) not in summarization._memories
        assert name in agent_retrieval._dense_ranker._cache


def test_archiving_a_cached_agent_needs_no_file_reads_afterwards(reads):
    selection("anything")  # all cards and embeddings cached
    for name in ["Email to Sarah", "Acme Contract", "Flight Booking"]:
        lifecycle.archive_agent(name)
        assert name in agent_retrieval._archived_records  # recorded from the cached card
    reads.clear()
    selection("dentist")
    assert sum(reads.values()) == 0
    assert_matches_reference()


def test_no_record_when_cached_history_is_already_stale():
    selection("anything")
    get_execution_agent_logs()._log_path("Acme Contract").open("a").write(
        '<agent_request timestamp="2026-12-01 10:00:00">acme invoice</agent_request>\n')
    lifecycle.archive_agent("Acme Contract")
    assert "Acme Contract" not in agent_retrieval._archived_records  # files changed since the card was cached
    assert_matches_reference()


def test_selected_archived_agent_gets_a_full_card_without_caching_it(reads):
    lifecycle.archive_agent("Acme Contract")
    selection("acme contract")
    reads.clear()
    got = selection("acme contract renewal")
    assert got[0][0].name == "Acme Contract" and got[0][0].archived
    assert got[0][0].recent_tasks == ["check the acme contract"]
    assert reads["Acme Contract"] == 1  # read for the prompt only
    assert "Acme Contract" not in agent_cards._history_cache


def test_rankings_scores_and_cards_match_reference_through_changes():
    assert_matches_reference()
    for name in ["Email to Sarah", "Acme Contract", "Hotel Invoice"]:
        lifecycle.archive_agent(name)
    assert_matches_reference()
    assert_matches_reference()  # warm: archived agents from their records

    get_execution_agent_logs()._log_path("Hotel Invoice").open("a").write(
        '<agent_request timestamp="2026-12-01 10:00:00">berlin hotel invoice too</agent_request>\n')
    assert_matches_reference()  # archived log changed on disk: re-read and re-embedded

    get_agent_working_memory("Acme Contract").write_summary_state(
        SummaryState(summary_text="- acme renewal due", last_index=0, updated_at=None, unsummarized_entries=[]))
    summarization.release_agent_working_memory("Acme Contract")
    assert_matches_reference()  # archived summary rewritten

    for agent in get_agent_roster()._agents:
        if agent["name"] == "Email to Sarah":
            agent["description"] = "sarah report and flight"
    assert_matches_reference()  # description changed

    assert_matches_reference(busy={"Acme Contract"})  # busy archived agent


def test_no_stale_embedding_after_archived_history_changes():
    lifecycle.archive_agent("Hotel Invoice")
    selection("hotel")
    old = agent_retrieval._dense_ranker._cache["Hotel Invoice"]
    get_execution_agent_logs()._log_path("Hotel Invoice").open("a").write(
        '<agent_request timestamp="2026-12-01 10:00:00">acme acme acme</agent_request>\n')
    got = dict((c.name, s) for c, s in selection("acme"))
    assert agent_retrieval._dense_ranker._cache["Hotel Invoice"][0] != old[0]  # re-embedded
    assert got == dict((c.name, s) for c, s in reference("acme"))


# ---------------------------------------------------------------- reactivation


def test_reactivation_restores_history_lazily_and_completely(reads):
    before = {c.name: c for c, _ in selection("acme contract")}["Acme Contract"]
    lifecycle.archive_agent("Acme Contract")
    selection("acme contract")
    get_agent_roster().reactivate("Acme Contract")
    assert "Acme Contract" not in agent_cards._history_cache  # nothing restored eagerly
    reads.clear()
    after = {c.name: c for c, _ in selection("acme contract")}["Acme Contract"]
    assert reads["Acme Contract"] == 1 and "Acme Contract" in agent_cards._history_cache
    assert "Acme Contract" not in agent_retrieval._archived_records
    assert after == before  # same history, active again
    assert_matches_reference()


def test_clear_drops_archived_records():
    lifecycle.archive_agent("Acme Contract")
    selection("acme")
    assert agent_retrieval._archived_records
    agent_retrieval.clear_retrieval_cache()
    assert agent_retrieval._archived_records == {} and agent_retrieval._dense_ranker._cache == {}
    assert_matches_reference()
