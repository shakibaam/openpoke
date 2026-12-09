"""Step 4: dense_threshold retrieval over active and archived agents.

No LLM and no embedding model: a fake encoder turns text into keyword-count vectors, so cosine
similarities are predictable. Logs, roster and triggers are real files in the test's temp folder.
"""
import asyncio
from collections import Counter

import numpy as np
import pytest

from server.agents.execution_agent import batch_manager
from server.agents.interaction_agent import agent as interaction_agent
from server.agents.interaction_agent import tools
from server.config import get_settings
from server.services.conversation import log as conversation_log_module
from server.services.execution import agent_retrieval, get_agent_roster, get_execution_agent_logs, lifecycle
from server.services.execution.agent_cards import build_cards, render_cards
from server.services.execution.agent_retrieval import DenseRanker, select_agents

VOCAB = ["sarah", "report", "acme", "contract", "flight", "berlin", "dentist", "newsletter"]


def fake_encode(texts):
    """One dimension per keyword (+1 shared dimension so unrelated texts are not exactly 0)."""
    return np.array([[text.lower().count(word) for word in VOCAB] + [0.1] for text in texts], dtype=float)


AGENTS = {
    "Email to Sarah": "find sarah's report",
    "Acme Contract": "check the acme contract",
    "Flight Booking": "book the berlin flight",
}


@pytest.fixture(autouse=True)
def mode(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "agent_retrieval", "dense_threshold")
    monkeypatch.setattr(settings, "agent_retrieval_top_k", 5)
    monkeypatch.setattr(settings, "agent_retrieval_threshold", 0.5)
    monkeypatch.setattr(settings, "delegation_prompt", "improved")
    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(fake_encode))
    monkeypatch.setattr(conversation_log_module, "_conversation_log",
                        conversation_log_module.ConversationLog(tmp_path / "conversation.log"))
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())

    async def no_execution(agent_name, instructions, request_id=None):
        return None

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", no_execution)
    return settings


def create(agents=AGENTS):
    roster, logs = get_agent_roster(), get_execution_agent_logs()
    for name, request in agents.items():
        roster.add_agent(name)
        logs.record_request(name, request)
        logs.record_agent_response(name, "done")


def names(cards):
    return [card.name for card in cards]


def send(agent_name, instructions="do it"):
    async def run():
        result = tools.send_message_to_agent(agent_name, instructions)
        await asyncio.sleep(0)
        return result

    return asyncio.run(run())


# ---------------------------------------------------------------- retrieval


def test_threshold_filters_even_when_fewer_agents_than_k():
    create()
    cards, total = select_agents("any news on the acme contract?")
    assert names(cards) == ["Acme Contract"] and total == 3  # 3 agents < k=5, still filtered


def test_no_agent_above_the_threshold_gives_an_empty_list():
    create()
    cards, total = select_agents("remind me about the dentist")
    assert cards == [] and total == 3
    section = interaction_agent._render_active_agents_section("remind me about the dentist")
    assert section == '<active_agents shown="0" total="3">\nNone\n</active_agents>'


def test_empty_roster():
    assert select_agents("anything") == ([], 0)


def test_ranks_best_first_and_caps_at_k(mode):
    create({f"Acme {i}": "acme contract " + "acme " * i for i in range(4)} | {"Flight Booking": "berlin flight"})
    mode.agent_retrieval_top_k = 2
    cards, total = select_agents("acme")
    assert len(cards) == 2 and total == 5
    assert names(cards) == ["Acme 3", "Acme 2"]  # most "acme"-like first


def test_threshold_is_inclusive_and_ties_keep_roster_order(mode):
    create({"Acme A": "acme", "Acme B": "acme"})
    ranker = DenseRanker(fake_encode)  # the exact score the ranker computes for both (identical) cards
    score = (ranker._agent_vectors(build_cards(["Acme A"])) @ ranker._embed(["acme"])[0])[0]
    mode.agent_retrieval_threshold = float(score)
    assert names(select_agents("acme")[0]) == ["Acme A", "Acme B"]


def test_archived_agents_are_retrieved_with_their_lifecycle():
    create()
    lifecycle.archive_agent("Email to Sarah")

    cards, total = select_agents("reply to sarah about the report")
    assert names(cards) == ["Email to Sarah"] and cards[0].archived and total == 3

    section = interaction_agent._render_active_agents_section("reply to sarah about the report")
    assert 'name="Email to Sarah" lifecycle="archived" status="idle"' in section


def test_active_agents_render_lifecycle_active_and_busy_separately():
    create()
    batch_manager.mark_agent_busy("Acme Contract")
    section = interaction_agent._render_active_agents_section("acme contract")
    assert 'name="Acme Contract" lifecycle="active" status="busy"' in section


def test_dense_threshold_falls_back_to_bm25_without_the_model(monkeypatch, caplog):
    create()

    def missing(texts):
        raise ImportError("sentence-transformers")

    monkeypatch.setattr(agent_retrieval, "_dense_ranker", DenseRanker(missing))
    cards, total = select_agents("acme contract")
    assert names(cards)[0] == "Acme Contract" and total == 3
    assert "falling back to BM25" in caplog.text


# ---------------------------------------------------------------- reactivation and capacity


def test_retrieved_archived_agent_is_reactivated_when_used():
    create()
    lifecycle.archive_agent("Email to Sarah")
    result = send("Email to Sarah", "reply to sarah's report")
    assert result.payload["reactivated"] is True and result.payload["new_agent_created"] is False
    assert names(select_agents("sarah report")[0]) == ["Email to Sarah"]
    assert select_agents("sarah report")[0][0].archived is False


def test_capacity_still_applies_to_reactivation(mode, monkeypatch):
    create()  # all three logged at the same time: ties keep roster order
    lifecycle.archive_agent("Email to Sarah")
    monkeypatch.setattr(mode, "max_active_agents", 2)

    result = send("Email to Sarah", "reply to sarah")
    assert result.payload["archived_agents"] == ["Acme Contract"]
    roster = get_agent_roster()
    assert roster.get_agents() == ["Email to Sarah", "Flight Booking"]
    # The agent archived to make room is still retrievable
    assert names(select_agents("acme contract")[0]) == ["Acme Contract"]


# ---------------------------------------------------------------- backward compatibility


@pytest.mark.parametrize("retrieval", ["all", "bm25", "dense"])
def test_other_modes_ignore_archived_agents_and_render_as_before(mode, retrieval):
    create()
    lifecycle.archive_agent("Email to Sarah")
    mode.agent_retrieval = retrieval

    cards, total = select_agents("sarah report")
    assert "Email to Sarah" not in names(cards) and total == 2
    rendered = interaction_agent._render_active_agents_section("sarah report")
    assert "lifecycle=" not in rendered


def test_render_cards_default_output_is_unchanged():
    create()
    rendered = render_cards(build_cards(["Acme Contract"]))
    assert rendered.startswith('<agent name="Acme Contract" status="idle" last_used=')


def test_archived_rules_are_only_added_in_dense_threshold_mode(mode):
    with_rules = interaction_agent.build_system_prompt()
    assert 'lifecycle="archived"' in with_rules and "archived_agents" in with_rules

    for retrieval in ["off", "all", "bm25", "dense"]:
        mode.agent_retrieval = retrieval
        assert interaction_agent.build_system_prompt() == interaction_agent.IMPROVED_SYSTEM_PROMPT
    mode.delegation_prompt = "original"
    mode.agent_retrieval = "dense_threshold"
    assert interaction_agent.build_system_prompt() == interaction_agent.SYSTEM_PROMPT
