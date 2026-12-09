"""Step 3: MAX_ACTIVE_AGENTS with least-recently-used archiving, checked when an agent becomes active.

No LLM: execution is a no-op; log timestamps come from a fake clock so LRU order is deterministic.
"""
import asyncio
from collections import Counter

import pytest

from server.agents.execution_agent import batch_manager
from server.agents.interaction_agent import tools
from server.config import get_settings
from server.services.execution import get_agent_roster, get_execution_agent_logs, lifecycle, log_store
from server.services.triggers import get_trigger_service


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())

    async def no_execution(agent_name, instructions, request_id=None):
        return None

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", no_execution)


@pytest.fixture
def clock(monkeypatch):
    """Log timestamps: set clock["now"] before writing entries."""
    state = {"now": "2026-12-01 09:00:00"}
    monkeypatch.setattr(log_store, "now_in_user_timezone", lambda fmt=None: state["now"])
    return state


@pytest.fixture
def limit(monkeypatch):
    def set_limit(value):
        monkeypatch.setattr(get_settings(), "max_active_agents", value)

    return set_limit


def send(agent_name, instructions="do it"):
    async def run():
        result = tools.send_message_to_agent(agent_name, instructions)
        await asyncio.sleep(0)
        return result

    return asyncio.run(run())


def use_agents(clock, names_and_times):
    """Send each agent one message at the given time (creating it)."""
    for name, timestamp in names_and_times:
        clock["now"] = timestamp
        send(name)


def active():
    return get_agent_roster().get_agents()


def archived():
    roster = get_agent_roster()
    return [name for name in roster.get_agents(include_archived=True) if roster.is_archived(name)]


def test_unlimited_by_default_archives_nothing(clock):
    assert get_settings().max_active_agents == 0
    use_agents(clock, [(f"Agent {i}", f"2026-12-01 09:0{i}:00") for i in range(8)])

    assert len(active()) == 8 and archived() == []


def test_creation_below_and_at_capacity(clock, limit):
    limit(3)
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00")])
    clock["now"] = "2026-12-01 09:02:00"
    result = send("C")  # third agent: exactly at the limit, nothing archived
    assert active() == ["A", "B", "C"] and "archived_agents" not in result.payload

    clock["now"] = "2026-12-01 09:03:00"
    result = send("D")  # would be the fourth: the least recently used (A) is archived first
    assert active() == ["B", "C", "D"]
    assert result.payload["archived_agents"] == ["A"]


def test_lru_uses_the_last_log_entry_not_creation_order(clock, limit):
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00"), ("C", "2026-12-01 09:02:00")])
    clock["now"] = "2026-12-01 10:00:00"
    send("A")  # A is now the most recently used
    limit(3)

    clock["now"] = "2026-12-01 10:01:00"
    send("D")
    assert archived() == ["B"]
    assert lifecycle.last_used("A") == "2026-12-01 10:00:00"


def test_reusing_an_active_agent_at_capacity_archives_nothing(clock, limit):
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00")])
    limit(2)
    clock["now"] = "2026-12-01 09:05:00"
    result = send("A")
    assert active() == ["A", "B"] and "archived_agents" not in result.payload


def test_busy_and_triggered_agents_are_protected(clock, limit):
    use_agents(clock, [("Busy", "2026-12-01 09:00:00"), ("Reminder", "2026-12-01 09:01:00"),
                       ("Paused", "2026-12-01 09:02:00"), ("Idle", "2026-12-01 09:03:00")])
    batch_manager.mark_agent_busy("Busy")
    triggers = get_trigger_service()
    triggers.create_trigger(agent_name="Reminder", payload="remind", start_time="2030-01-01T09:00:00")
    triggers.create_trigger(agent_name="Paused", payload="remind", start_time="2030-01-01T09:00:00", status="paused")
    limit(4)

    clock["now"] = "2026-12-01 10:00:00"
    send("New")
    assert archived() == ["Idle"]  # the oldest three are protected, so the newest idle one goes


def test_completed_triggers_do_not_protect(clock, limit):
    use_agents(clock, [("Done Reminder", "2026-12-01 09:00:00"), ("Other", "2026-12-01 09:01:00")])
    get_trigger_service().create_trigger(agent_name="Done Reminder", payload="remind",
                                         start_time="2030-01-01T09:00:00", status="completed")
    limit(2)
    clock["now"] = "2026-12-01 10:00:00"
    send("New")
    assert archived() == ["Done Reminder"]


def test_reactivation_at_capacity_archives_another_agent(clock, limit):
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00"), ("C", "2026-12-01 09:02:00")])
    lifecycle.archive_agent("A")
    limit(2)

    clock["now"] = "2026-12-01 10:00:00"
    result = send("A")  # A comes back; B is now the least recently used active agent
    assert result.payload["reactivated"] is True and result.payload["new_agent_created"] is False
    assert result.payload["archived_agents"] == ["B"]
    assert active() == ["A", "C"] and archived() == ["B"]


def test_archives_several_when_already_over_the_limit(clock, limit):
    use_agents(clock, [(name, f"2026-12-01 09:0{i}:00") for i, name in enumerate("ABCDE")])
    limit(2)  # lowered while 5 are active

    clock["now"] = "2026-12-01 10:00:00"
    result = send("F")
    assert result.payload["archived_agents"] == ["A", "B", "C", "D"]
    assert active() == ["E", "F"]


def test_soft_cap_when_no_agent_can_be_archived(clock, limit, caplog):
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00")])
    batch_manager.mark_agent_busy("A")
    batch_manager.mark_agent_busy("B")
    limit(2)

    clock["now"] = "2026-12-01 10:00:00"
    result = send("C")
    assert result.success and result.payload["new_agent_created"] is True
    assert active() == ["A", "B", "C"] and archived() == []
    assert "exceed MAX_ACTIVE_AGENTS=2" in caplog.text


def test_soft_cap_archives_what_it_can(clock, limit):
    use_agents(clock, [("A", "2026-12-01 09:00:00"), ("B", "2026-12-01 09:01:00"), ("C", "2026-12-01 09:02:00")])
    batch_manager.mark_agent_busy("A")
    batch_manager.mark_agent_busy("B")
    limit(1)
    clock["now"] = "2026-12-01 10:00:00"
    send("D")
    assert archived() == ["C"] and active() == ["A", "B", "D"]


def test_missing_and_identical_timestamps_are_deterministic(clock, limit):
    roster = get_agent_roster()
    roster.add_agent("No Log 1")  # in the roster but never used: no timestamp, oldest
    roster.add_agent("No Log 2")
    use_agents(clock, [("Same 1", "2026-12-01 09:00:00"), ("Same 2", "2026-12-01 09:00:00")])
    limit(2)

    clock["now"] = "2026-12-01 10:00:00"
    first = send("New").payload["archived_agents"]
    # No timestamp first, then equal timestamps in roster (creation) order
    assert first == ["No Log 1", "No Log 2", "Same 1"]


def test_archiving_for_capacity_keeps_logs_and_descriptions(clock, limit):
    clock["now"] = "2026-12-01 09:00:00"
    asyncio.run(_send_with_description("Email to Sarah", "Q3 report emails"))
    limit(1)
    clock["now"] = "2026-12-01 10:00:00"
    send("Acme Contract")

    roster = get_agent_roster()
    assert roster.is_archived("Email to Sarah")
    assert roster.get_description("Email to Sarah") == "Q3 report emails"
    assert [tag for tag, _, _ in get_execution_agent_logs().iter_entries("Email to Sarah")] == ["agent_request"]


async def _send_with_description(name, description):
    tools.send_message_to_agent(name, "find the Q3 report", description)
    await asyncio.sleep(0)
