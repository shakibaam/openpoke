"""Shared harness for the lifecycle evaluations (calibrate.py, simulate.py, evaluate.py).

Builds an agent world from scenarios.json through the real stores, runs the real InteractionAgentRuntime with
delegated tasks never executed, records LLM calls, and scores delegations against a case's valid decisions.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from html import unescape
from itertools import permutations
from pathlib import Path
from typing import List

from ...agents.interaction_agent import agent as interaction_agent_module
from ...agents.interaction_agent import tools as tools_module
from ...agents.interaction_agent.runtime import InteractionAgentRuntime
from ...agents.execution_agent.runtime import ExecutionResult
from ...services.conversation import log as conversation_log_module
from ...services.conversation.summarization import SummaryState, working_memory_log
from ...services.execution import agent_retrieval, log_store, roster as roster_module
from .dataset import CLARIFY, NEW

DATASET_PATH = Path(__file__).with_name("scenarios.json")
_AGENT_NAME = re.compile(r'<agent name="([^"]*)"')


# ---------------------------------------------------------------- LLM call recording


class CallRecorder:
    """Wraps request_chat_completion: records tokens, latency and API errors of every call."""

    def __init__(self, real_call, dry_run: bool):
        self.real_call, self.dry_run = real_call, dry_run
        self.calls: List[dict] = []
        self.errors: List[str] = []

    async def __call__(self, **kwargs):
        started = time.perf_counter()
        try:
            response = _fake_response(kwargs) if self.dry_run else await self.real_call(**kwargs)
        except Exception as exc:
            self.errors.append(str(exc))
            raise
        usage = response.get("usage") or {}
        self.calls.append({
            "model": kwargs.get("model"),
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "latency_s": round(time.perf_counter() - started, 3),
        })
        return response


def _fake_response(kwargs: dict) -> dict:
    """Dry run: delegate once to the first listed agent (or a new one), then stop. Tokens = characters / 4."""
    messages = kwargs["messages"]
    prompt_chars = len(kwargs.get("system") or "") + len(json.dumps(kwargs.get("tools") or [])) + sum(
        len(m.get("content") or "") for m in messages)
    if any(m["role"] == "tool" for m in messages):
        message = {"content": "On it."}
    else:
        names = _AGENT_NAME.findall(messages[0]["content"])
        args = {"agent_name": unescape(names[0]) if names else "Dry Run Agent", "instructions": "dry run"}
        message = {"content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "send_message_to_agent", "arguments": json.dumps(args)}}]}
    return {"choices": [{"message": message}],
            "usage": {"prompt_tokens": prompt_chars // 4, "completion_tokens": 30}}


# ---------------------------------------------------------------- state


@contextmanager
def _clock(module):
    """Inside the block, module.now_in_user_timezone returns clock["now"] (the dataset's timestamps)."""
    original, clock = module.now_in_user_timezone, {}
    module.now_in_user_timezone = lambda fmt=None: clock["now"]
    try:
        yield clock
    finally:
        module.now_in_user_timezone = original


def build_template(data: dict, size: int, folder: Path) -> None:
    """Roster, execution logs and summaries for one roster size, written through the real stores."""
    agents = {a["name"]: a for a in data["agents"]}
    store = log_store.ExecutionAgentLogStore(folder)
    roster = roster_module.AgentRoster(folder / "roster.json")
    with _clock(log_store) as clock:
        for name in data["rosters"][str(size)]:
            agent = agents[name]
            roster.add_agent(name, agent["description"])
            for r in agent["requests"]:
                clock["now"] = r["timestamp"]
                store.record_request(name, r["instructions"])
                store.record_action(name, f"Calling {r['tool']} with: {r['args'][:200]}")
                store.record_tool_response(name, r["tool"], r["result"][:500])
                store.record_agent_response(name, r["response"])
            if agent["summary"]:
                entries = len(list(store.iter_entries(name)))
                memory = working_memory_log.WorkingMemoryLog(store._log_path(name).with_suffix(".memory"))
                memory.write_summary_state(SummaryState(summary_text=agent["summary"], last_index=entries - 1))


def _use_folder(folder: Path) -> None:
    """Point every store the interaction agent uses at this case's folder."""
    log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(folder)
    roster_module._agent_roster = roster_module.AgentRoster(folder / "roster.json")
    working_memory_log._working_memory_log = working_memory_log.WorkingMemoryLog(folder / "poke_working_memory.log")
    conversation_log_module._conversation_log = conversation_log_module.ConversationLog(folder / "poke_conversation.log")


def _write_context(case: dict) -> None:
    log = conversation_log_module.get_conversation_log()
    record = {"user_message": log.record_user_message, "agent_message": log.record_agent_message,
              "poke_reply": log.record_reply}
    with _clock(conversation_log_module) as clock:
        for entry in case["context"]:
            clock["now"] = entry["timestamp"]
            record[entry["tag"]](entry["text"])


# ---------------------------------------------------------------- one case


async def _run_case(case: dict, recorder: CallRecorder, probe: dict) -> dict:
    calls_before, errors_before = len(recorder.calls), len(recorder.errors)
    started = time.perf_counter()
    result = await InteractionAgentRuntime().execute(case["request"])
    routing_latency = time.perf_counter() - started
    calls = recorder.calls[calls_before:]
    api_errors = recorder.errors[errors_before:]
    return {
        "routing_latency_s": round(routing_latency, 3),
        "runtime_success": result.success,
        "runtime_error": result.error,
        "final_response": result.response,
        "api_error": api_errors[0] if api_errors else None,
        "llm_calls": len(calls),
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "llm_latency_s": round(sum(c["latency_s"] for c in calls), 3),
        "retrieval_ms": probe.get("retrieval_ms"),
        "shown_agents": probe.get("shown", []),
        "total_agents": probe.get("total"),
    }


def _install_probes(probe: dict, delegations: List[dict], replies: List[str]):
    """Time the <active_agents> section, capture send_message_to_agent calls and user replies. Returns an undo."""
    original_section = interaction_agent_module._render_active_agents_section
    original_send = tools_module.send_message_to_agent
    original_reply = tools_module.send_message_to_user
    original_execute = tools_module._EXECUTION_BATCH_MANAGER.execute_agent

    def timed_section(latest_text):
        started = time.perf_counter()
        section = original_section(latest_text)
        probe["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 2)
        probe["shown"] = [unescape(n) for n in _AGENT_NAME.findall(section)]
        probe["total"] = len(roster_module.get_agent_roster().get_agents())
        return section

    def capturing_send(agent_name, instructions, agent_description=""):
        result = original_send(agent_name, instructions, agent_description)
        delegations.append({"requested_name": agent_name, "agent_name": result.payload.get("agent_name"),
                            "new_agent_created": result.payload.get("new_agent_created"),
                            "agent_description": agent_description, "instructions": instructions})
        return result

    def capturing_reply(message):
        replies.append(message)
        return original_reply(message)

    async def no_execution(agent_name, instructions, request_id=None):
        return ExecutionResult(agent_name=agent_name, success=True, response="not executed (evaluation)")

    interaction_agent_module._render_active_agents_section = timed_section
    tools_module.send_message_to_agent = capturing_send
    tools_module.send_message_to_user = capturing_reply
    tools_module._EXECUTION_BATCH_MANAGER.execute_agent = no_execution

    def undo():
        interaction_agent_module._render_active_agents_section = original_section
        tools_module.send_message_to_agent = original_send
        tools_module.send_message_to_user = original_reply
        tools_module._EXECUTION_BATCH_MANAGER.execute_agent = original_execute

    return undo


# ---------------------------------------------------------------- scoring


def targets_of(delegations: List[dict]) -> List[str]:
    """Each delegation's target: the existing agent it went to, or NEW if it created one (in this case)."""
    created, targets = set(), []
    for d in delegations:
        if d["new_agent_created"] or d["agent_name"] in created:
            created.add(d["agent_name"])
            targets.append(NEW)
        else:
            targets.append(d["agent_name"])
    return targets


def matches(targets: List[str], decisions: list, asked_question: bool) -> bool:
    """True if the delegations equal one valid alternative.

    CLARIFY: no delegation and the reply asks a question. A list of slots: same number of delegations,
    matched one-to-one onto the slots (an empty list = no delegation, any reply)."""
    for alternative in decisions:
        if alternative == CLARIFY:
            if not targets and asked_question:
                return True
        elif len(alternative) == len(targets) and any(
            all(t in slot for t, slot in zip(order, alternative)) for order in permutations(targets)
        ):
            return True
    return False


def recall(decisions: list, shown: List[str]) -> dict:
    """Recall@k and Recall@1 over delegations that must go to an existing agent (slots without NEW).

    Recall@k: share of those slots with a valid agent anywhere in the shown list (best alternative).
    Recall@1: only for answers that are a single such delegation; the first shown agent is valid."""
    alternatives = [alt for alt in decisions if alt != CLARIFY]
    at_k = [sum(any(t in shown for t in slot) for slot in reuse) / len(reuse)
            for alt in alternatives if (reuse := [slot for slot in alt if NEW not in slot])]
    at_1 = [bool(shown) and shown[0] in alt[0] for alt in alternatives if len(alt) == 1 and NEW not in alt[0]]
    return {"recall_at_k": max(at_k) if at_k else None, "recall_at_1": float(max(at_1)) if at_1 else None}


def score(case: dict, run: dict, delegations: List[dict], replies: List[str]) -> dict:
    targets = targets_of(delegations)
    decisions = case["decisions"]
    lists = [alt for alt in decisions if alt != CLARIFY]
    asked = any("?" in text for text in [*replies, run.get("final_response") or ""])
    if run["api_error"]:
        outcome = "error"
    else:
        outcome = "correct" if matches(targets, decisions, asked) else "incorrect"
    return {
        "targets": targets,
        "asked_question": asked,
        "replies": replies,
        "outcome": outcome,
        "delegations_count": len(delegations),
        "created_new": NEW in targets,
        # creating an agent is never right here: some answer reuses an agent and none allows NEW or CLARIFY
        "reuse_only": any(lists) and len(lists) == len(decisions) and not any(NEW in slot for alt in lists for slot in alt),
        # every valid answer has at most one delegation
        "single_delegation": all(len(alt) <= 1 for alt in lists),
        **recall(decisions, run["shown_agents"]),
    }


def _load_dense_model() -> float:
    """Load the real MiniLM model up front; fail loudly instead of falling back to BM25."""
    started = time.perf_counter()
    try:
        agent_retrieval._dense_ranker._encoder()
    except ImportError as exc:
        raise SystemExit(f"Dense retrieval needs sentence-transformers ({exc}). "
                         "Install: pip install -r server/requirements-retrieval.txt")
    return round(time.perf_counter() - started, 2)


def _no_bm25_fallback(*args, **kwargs):
    raise RuntimeError("BM25 fallback during dense evaluation")
