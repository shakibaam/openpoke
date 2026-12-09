"""Step 1: busy agents are tracked across every ExecutionBatchManager, from submission to the end.

No LLM: the execution runtime is replaced by a fake that waits on an asyncio.Event, so each test
decides exactly when an execution finishes, fails or is cancelled.
"""
import asyncio
from collections import Counter

import pytest

from server.agents.execution_agent import batch_manager
from server.agents.execution_agent.batch_manager import ExecutionBatchManager, busy_agent_names
from server.agents.execution_agent.runtime import ExecutionResult
from server.agents.interaction_agent import tools


class FakeRuntime:
    """Stands in for ExecutionAgentRuntime. Each execution waits until the test releases it."""

    gates: dict = {}
    fail: set = set()

    def __init__(self, agent_name):
        self.agent_name = agent_name

    async def execute(self, instructions):
        await FakeRuntime.gates[instructions].wait()
        if instructions in FakeRuntime.fail:
            raise RuntimeError("tool crashed")
        return ExecutionResult(agent_name=self.agent_name, success=True, response="done")


@pytest.fixture(autouse=True)
def fake_execution(monkeypatch):
    monkeypatch.setattr(batch_manager, "_busy_agents", Counter())
    monkeypatch.setattr(batch_manager, "ExecutionAgentRuntime", FakeRuntime)
    monkeypatch.setattr(FakeRuntime, "gates", {})
    monkeypatch.setattr(FakeRuntime, "fail", set())

    async def no_dispatch(self, payload):  # don't wake the interaction agent (it would call the LLM)
        return None

    monkeypatch.setattr(ExecutionBatchManager, "_dispatch_to_interaction_agent", no_dispatch)


def gate(instructions):
    FakeRuntime.gates[instructions] = asyncio.Event()
    return FakeRuntime.gates[instructions]


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def test_trigger_style_manager_is_visible_and_released_on_success():
    async def run():
        trigger_manager = ExecutionBatchManager()  # what the trigger scheduler creates per trigger
        done = gate("weekly digest")
        task = asyncio.create_task(trigger_manager.execute_agent("Digest", "weekly digest"))
        await settle()
        assert busy_agent_names() == {"Digest"}
        assert tools.busy_agent_names() == {"Digest"}  # the interaction agent sees it too

        done.set()
        result = await task
        assert result.success
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_concurrent_executions_of_one_agent_stay_busy_until_the_last_ends():
    async def run():
        first, second = gate("first"), gate("second")
        a = asyncio.create_task(ExecutionBatchManager().execute_agent("Inbox", "first"))
        b = asyncio.create_task(ExecutionBatchManager().execute_agent("Inbox", "second"))
        await settle()
        assert batch_manager._busy_agents["Inbox"] == 2

        first.set()
        await a
        assert busy_agent_names() == {"Inbox"}  # second is still running

        second.set()
        await b
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_released_on_failure_and_timeout():
    async def run():
        FakeRuntime.fail.add("crash")
        gate("crash").set()
        failed = await ExecutionBatchManager().execute_agent("Crashy", "crash")
        assert failed.success is False
        assert busy_agent_names() == set()

        gate("never")  # never released
        timed_out = await ExecutionBatchManager(timeout_seconds=0.01).execute_agent("Slow", "never")
        assert timed_out.error == "Timeout"
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_released_on_cancellation_while_running():
    async def run():
        gate("long")
        task = asyncio.create_task(ExecutionBatchManager().execute_agent("Long", "long"))
        await settle()
        assert busy_agent_names() == {"Long"}

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_released_on_cancellation_while_waiting_for_the_batch_lock():
    async def run():
        manager = ExecutionBatchManager()
        await manager._batch_lock.acquire()  # registration will block here
        task = asyncio.create_task(manager.execute_agent("Blocked", "x"))
        await settle()
        assert busy_agent_names() == {"Blocked"}

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        manager._batch_lock.release()
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_send_message_marks_busy_at_submission_before_execution_starts():
    async def run():
        done = gate("draft a reply")
        result = tools.send_message_to_agent("Email to Sarah", "draft a reply")
        assert result.success
        # The task has been created but has not run yet: the agent must already count as busy.
        assert busy_agent_names() == {"Email to Sarah"}

        await settle()  # now it runs: submission + execution both hold it
        assert batch_manager._busy_agents["Email to Sarah"] == 2

        done.set()
        await settle()
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_submission_is_released_if_the_task_is_cancelled_before_it_starts(monkeypatch):
    async def run():
        created = []
        original_create_task = asyncio.get_running_loop().create_task

        def capture(coro):
            created.append(original_create_task(coro))
            return created[-1]

        monkeypatch.setattr(asyncio.get_running_loop(), "create_task", capture)
        tools.send_message_to_agent("Email to Sarah", "draft a reply")
        assert busy_agent_names() == {"Email to Sarah"}

        created[0].cancel()  # before its first step: its finally blocks never run
        await settle()
        assert busy_agent_names() == set()

    asyncio.run(run())


def test_mark_idle_never_goes_negative_or_leaves_zero_entries():
    batch_manager.mark_agent_busy("A")
    batch_manager.mark_agent_idle("A")
    assert busy_agent_names() == set()
    assert "A" not in batch_manager._busy_agents
