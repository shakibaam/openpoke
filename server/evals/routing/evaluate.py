"""Evaluate agent routing (Problems 2 & 3): which agent the interaction agent delegates to.

  A baseline  names only,  full roster,  original prompt, exact name matching (original OpenPoke)
  B improved  agent cards, full roster,  improved prompt, slug name matching
  C bm25      agent cards, top-5 BM25,   improved prompt, slug name matching
  D dense     agent cards, top-5 MiniLM, improved prompt, slug name matching

For every roster size, configuration and case:
1. Copy a prebuilt roster (roster.json, execution logs, summaries) into a fresh folder: identical start state.
2. Write the case's earlier conversation, then run the real InteractionAgentRuntime.execute(request):
   real prompt builder, agent cards, retrieval and tool schemas. Real send_message_to_agent (roster and
   name matching included), but delegated tasks are never executed: no Gmail, no execution agents.
3. Score the captured delegations against the case's valid decisions.

Run:
  python -m server.evals.routing.evaluate --retrieval-only             # no LLM: Recall@1/@5, context size
  python -m server.evals.routing.evaluate --dry-run                    # fake LLM, real retrieval
  python -m server.evals.routing.evaluate --size 50 --config A --config C
  python -m server.evals.routing.evaluate --report results/<timestamp> # re-print a saved run
  python -m server.evals.routing.evaluate --report results/<timestamp> --common --config A --config B --config C
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from html import unescape
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional

from ...agents.interaction_agent import agent as interaction_agent_module
from ...agents.interaction_agent import runtime as interaction_runtime_module
from ...agents.interaction_agent import tools as tools_module
from ...agents.interaction_agent.runtime import InteractionAgentRuntime
from ...agents.execution_agent.batch_manager import PendingExecution
from ...agents.execution_agent.runtime import ExecutionResult
from ...config import get_settings
from ...services.conversation import log as conversation_log_module
from ...services.conversation.summarization import SummaryState, working_memory_log
from ...services.execution import agent_retrieval, log_store, roster as roster_module
from ...services.execution.summarization import forget_agent_working_memories
from ..summarization.evaluate import _cost, fetch_prices
from .dataset import CASE_TYPES, CLARIFY, NEW

DATASET_PATH = Path(__file__).with_name("scenarios.json")
RESULTS_DIR = Path(__file__).with_name("results")
TOP_K = 5
CONFIGS = {
    "A": {"agent_retrieval": "off", "delegation_prompt": "original", "agent_name_matching": "exact"},
    "B": {"agent_retrieval": "all", "delegation_prompt": "improved", "agent_name_matching": "slug"},
    "C": {"agent_retrieval": "bm25", "delegation_prompt": "improved", "agent_name_matching": "slug"},
    "D": {"agent_retrieval": "dense", "delegation_prompt": "improved", "agent_name_matching": "slug"},
}
CONFIG_LABELS = {"A": "A baseline", "B": "B cards", "C": "C BM25", "D": "D dense"}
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


def _start_busy(case: dict) -> List[str]:
    """Busy agents: the request is in their log and the real batch manager lists it as running."""
    logs, pending = log_store.get_execution_agent_logs(), tools_module._EXECUTION_BATCH_MANAGER._pending
    ids = []
    with _clock(log_store) as clock:
        for i, busy in enumerate(case["busy"]):
            clock["now"] = busy["timestamp"]
            logs.record_request(busy["agent"], busy["instructions"])
            ids.append(f"eval-busy-{i}")
            pending[ids[-1]] = PendingExecution(request_id=ids[-1], agent_name=busy["agent"],
                                                instructions=busy["instructions"], batch_id="eval")
    return ids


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


def _context_only(case: dict, probe: dict) -> dict:
    """Build the first LLM request exactly as InteractionAgentRuntime.execute does, without calling the LLM."""
    log = conversation_log_module.get_conversation_log()
    transcript = log.load_transcript()  # conversation summarization is off in the evaluation
    log.record_user_message(case["request"])
    messages = interaction_agent_module.prepare_message_with_history(case["request"], transcript, message_type="user")
    chars = (len(interaction_agent_module.build_system_prompt()) + len(json.dumps(tools_module.get_tool_schemas()))
             + sum(len(m["content"]) for m in messages))
    return {"context_tokens_est": chars // 4, "retrieval_ms": probe.get("retrieval_ms"),
            "shown_agents": probe.get("shown", []), "total_agents": probe.get("total")}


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


# ---------------------------------------------------------------- aggregation


def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _rate(rows, condition) -> Optional[float]:
    return round(sum(map(condition, rows)) / len(rows), 3) if rows else None


def aggregate(predictions: List[dict], llm_calls: Dict[str, List[dict]], prices: dict, dense_cold: dict) -> dict:
    metrics = {}
    for key in sorted({(p["size"], p["config"]) for p in predictions}):
        size, config = key
        rows = [p for p in predictions if (p["size"], p["config"]) == key]
        ok = [p for p in rows if p["outcome"] != "error"]  # API errors are excluded, not counted as wrong
        warm = [p for p in rows if not p.get("cold_start")]
        calls = llm_calls.get(f"{size}/{config}", [])
        metrics.setdefault(str(size), {})[config] = {
            "cases": len(rows),
            "api_errors": len(rows) - len(ok),
            "recall_at_k": _round(_mean(p["recall_at_k"] for p in rows)),
            "recall_at_1": _round(_mean(p["recall_at_1"] for p in rows)) if config in ("C", "D") else None,
            "routing_accuracy": _rate(ok, lambda p: p["outcome"] == "correct"),
            "redundant_creation_rate": _rate([p for p in ok if p["reuse_only"]], lambda p: p["created_new"]),
            "unnecessary_split_rate": _rate([p for p in ok if p["single_delegation"]], lambda p: p["delegations_count"] > 1),
            "missed_parallel_rate": _rate([p for p in ok if p["type"] == "independent"], lambda p: p["delegations_count"] < 2),
            "no_delegation_rate": _rate(ok, lambda p: p["delegations_count"] == 0),
            "accuracy_by_type": {t: _rate([p for p in ok if p["type"] == t], lambda p: p["outcome"] == "correct")
                                 for t in CASE_TYPES},
            "input_tokens_mean": _round(_mean(p["input_tokens"] for p in ok), 0),
            "output_tokens_mean": _round(_mean(p["output_tokens"] for p in ok), 0),
            "llm_calls_mean": _round(_mean(p["llm_calls"] for p in ok), 2),
            "retrieval_ms_mean": _round(_mean(p["retrieval_ms"] for p in warm), 2),
            "retrieval_ms_cold": dense_cold.get(str(size)) if config == "D" else None,
            "routing_latency_s_mean": _round(_mean(p["routing_latency_s"] for p in ok), 3),
            "llm_latency_s_mean": _round(_mean(p["llm_latency_s"] for p in ok), 3),
            "cost_usd": round(_cost(calls, prices), 4),
        }
    return metrics


def _round(value, digits=3):
    return None if value is None else round(value, digits) if digits else round(value)


def _print_table(metrics: dict, dense_model_load_s: Optional[float]) -> None:
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    num = lambda fmt: (lambda v: "n/a" if v is None else fmt.format(v))  # noqa: E731
    rows = [
        ("Main", [("Recall@5 (A/B show all)", pct, "recall_at_k"),
                  ("Routing accuracy", pct, "routing_accuracy"),
                  ("Redundant agent creation", pct, "redundant_creation_rate")]),
        ("Supplementary", [("Input tokens / request", num("{:,.0f}"), "input_tokens_mean"),
                           ("LLM cost (USD, all cases)", num("${:.4f}"), "cost_usd")]),
    ]
    for size, by_config in sorted(metrics.items(), key=lambda kv: int(kv[0])):
        configs = sorted(by_config)
        print(f"\nRoster of {size} agents ({by_config[configs[0]]['cases']} cases)")
        print(f"  {'':<30}" + "".join(f"{CONFIG_LABELS[c]:>13}" for c in configs))
        for title, items in rows:
            print(f"  {title}")
            for label, fmt, key in items:
                print(f"    {label:<28}" + "".join(f"{fmt(by_config[c][key]):>13}" for c in configs))
        errors = {c: by_config[c]["api_errors"] for c in configs if by_config[c]["api_errors"]}
        if errors:
            print(f"  API errors (excluded): {errors}")
    print("Details (Recall@1, splitting, accuracy by case type, latency, per-case predictions): "
          "metrics.json, predictions.jsonl")


# ---------------------------------------------------------------- main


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


def _save_retrieval_only(predictions, dense_cold, dense_model_load_s, out, sizes, configs, cases) -> None:
    results = {}
    for size, config in sorted({(p["size"], p["config"]) for p in predictions}):
        rows = [p for p in predictions if (p["size"], p["config"]) == (size, config)]
        warm = [p for p in rows if not p["cold_start"]]
        results.setdefault(str(size), {})[config] = {
            "cases": len(rows),
            "recall_at_1": _round(_mean(p["recall_at_1"] for p in rows)) if config in ("C", "D") else None,
            "recall_at_k": _round(_mean(p["recall_at_k"] for p in rows)),
            "recall_at_1_cases": sum(p["recall_at_1"] is not None for p in rows),
            "recall_at_k_cases": sum(p["recall_at_k"] is not None for p in rows),
            "context_tokens_est_mean": _round(_mean(p["context_tokens_est"] for p in rows), 0),
            "retrieval_ms_mean": _round(_mean(p["retrieval_ms"] for p in warm), 2),
            "retrieval_ms_cold": dense_cold.get(str(size)) if config == "D" else None,
        }
    out = out or RESULTS_DIR / ("retrieval-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "retrieval_predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    run = {"top_k": TOP_K, "sizes": sizes, "configs": configs, "cases": [c["id"] for c in cases],
           "dense_model_load_s": dense_model_load_s}
    (out / "retrieval_metrics.json").write_text(json.dumps({"results": results, "run": run}, indent=2), encoding="utf-8")

    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    for size, by_config in sorted(results.items(), key=lambda kv: int(kv[0])):
        cs = sorted(by_config)
        first = by_config[cs[0]]
        print(f"\nRoster of {size} agents ({first['cases']} cases; Recall@5 over {first['recall_at_k_cases']})")
        print(f"  {'':<32}" + "".join(f"{CONFIG_LABELS[c]:>13}" for c in cs))
        for label, fmt, key in [("Recall@5 (A/B show all)", pct, "recall_at_k"),
                                ("Context, first call (est. tokens)", "{:,.0f}".format, "context_tokens_est_mean")]:
            print(f"  {label:<32}" + "".join(f"{fmt(by_config[c][key]):>13}" for c in cs))
    print(f"Details (Recall@1, latency): {out / 'retrieval_metrics.json'}")


def compare_common(folder: Path, configs: List[str]) -> None:
    """Fair comparison from saved predictions: only the cases that every given configuration completed
    (no API error), per roster size. No LLM calls. Saves common_comparison_<configs>.json next to the results."""
    predictions = [json.loads(line) for line in (folder / "predictions.jsonl").open(encoding="utf-8")]
    prices = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["run"]["price_per_million_tokens"]
    results = {}
    for size in sorted({p["size"] for p in predictions}):
        rows = [p for p in predictions if p["size"] == size and p["config"] in configs]
        done = {c: {p["case_id"] for p in rows if p["config"] == c and p["outcome"] != "error"} for c in configs}
        common = set.intersection(*done.values())
        by_config = {}
        for c in configs:
            ok = [p for p in rows if p["config"] == c and p["case_id"] in common]
            cost = sum(_cost([{"model": m, "input_tokens": p["input_tokens"], "output_tokens": p["output_tokens"]}
                              for m in prices], prices) for p in ok)
            by_config[c] = {
                "cases": len(ok),
                "recall_at_k": _round(_mean(p["recall_at_k"] for p in ok)),
                "routing_accuracy": _rate(ok, lambda p: p["outcome"] == "correct"),
                "redundant_creation_rate": _rate([p for p in ok if p["reuse_only"]], lambda p: p["created_new"]),
                "redundant_creation_cases": sum(p["reuse_only"] for p in ok),
                "input_tokens_mean": _round(_mean(p["input_tokens"] for p in ok), 0),
                "llm_calls_mean": _round(_mean(p["llm_calls"] for p in ok), 2),
                "cost_per_case_usd": round(cost / len(ok), 4) if ok else None,
                "accuracy_by_type": {t: _rate([p for p in ok if p["type"] == t], lambda p: p["outcome"] == "correct")
                                     for t in CASE_TYPES},
                "incorrect_cases": sorted(p["case_id"] for p in ok if p["outcome"] == "incorrect"),
            }
        results[str(size)] = {"common_cases": sorted(common), "completed": {c: len(d) for c, d in done.items()},
                              "by_config": by_config}

        pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
        print(f"\nRoster of {size} agents: {len(common)} cases completed by all of {', '.join(configs)} "
              f"(completed: {results[str(size)]['completed']})")
        print(f"  {'':<30}" + "".join(f"{CONFIG_LABELS[c]:>13}" for c in configs))
        for label, fmt, key in [("Recall@5 (A/B show all)", pct, "recall_at_k"),
                                ("Routing accuracy", pct, "routing_accuracy"),
                                ("Redundant agent creation", pct, "redundant_creation_rate"),
                                ("Input tokens / request", "{:,.0f}".format, "input_tokens_mean"),
                                ("LLM calls / request", "{:.1f}".format, "llm_calls_mean"),
                                ("Cost / request (USD)", "${:.4f}".format, "cost_per_case_usd")]:
            print(f"    {label:<28}" + "".join(f"{fmt(by_config[c][key]):>13}" for c in configs))
    name = f"common_comparison_{''.join(configs)}.json"
    (folder / name).write_text(json.dumps({"configs": configs, "results": results}, indent=2),
                                                   encoding="utf-8")
    print(f"Saved {folder / name}")


def report(folder: Path) -> None:
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    _print_table(metrics["results"], metrics["run"].get("dense_model_load_s"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, action="append", help="roster size (repeatable): 10, 50, 200")
    parser.add_argument("--config", action="append", choices=list(CONFIGS), help="configuration (repeatable)")
    parser.add_argument("--case", action="append", help="case id (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="fake LLM (retrieval and dense model are real)")
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM: Recall@1/@5 and context size")
    parser.add_argument("--out", type=Path, help="output folder (default: results/<timestamp>)")
    parser.add_argument("--report", type=Path, help="re-print the table of a saved results folder")
    parser.add_argument("--common", action="store_true",
                        help="with --report and --config: compare only cases every given config completed")
    args = parser.parse_args()
    if args.report and args.common:
        return compare_common(args.report, args.config or list(CONFIGS))
    if args.report:
        return report(args.report)
    logging.disable(logging.INFO)  # per-call INFO logs (app, httpx, Hugging Face) would drown the output

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    sizes = args.size or data["roster_sizes"]
    configs = args.config or list(CONFIGS)
    cases = [c for c in data["cases"] if not args.case or c["id"] in args.case]
    if bad := set(map(str, sizes)) - set(data["rosters"]):
        parser.error(f"unknown roster size(s): {', '.join(sorted(bad))}")
    if args.case and len(cases) != len(set(args.case)):
        parser.error("unknown case id(s)")

    settings = get_settings()
    if args.retrieval_only:
        args.dry_run = True  # no LLM call is made at all; this only lets the runtime classes load
    if args.dry_run:
        settings.openrouter_api_key = settings.openrouter_api_key or "dry-run"
    elif not settings.openrouter_api_key:
        parser.error("OPENROUTER_API_KEY is not set (or use --dry-run)")
    model = settings.interaction_agent_model
    prices = {model: {"input": 0.0, "output": 0.0}} if args.dry_run else fetch_prices([model])
    print(f"interaction model: {model} | prices (USD per 1M tokens): {prices[model]}")
    dense_model_load_s = _load_dense_model() if "D" in configs else None

    saved_settings = {k: getattr(settings, k) for k in [*CONFIGS["A"], "agent_retrieval_top_k",
                                                        "conversation_summary_threshold", "execution_summary_threshold"]}
    saved_stores = (log_store._execution_agent_logs, roster_module._agent_roster,
                    working_memory_log._working_memory_log, conversation_log_module._conversation_log)
    saved_bm25 = agent_retrieval.rank_bm25
    recorder = CallRecorder(interaction_runtime_module.request_chat_completion, args.dry_run)
    interaction_runtime_module.request_chat_completion = recorder
    # No background summarization: nothing may call an LLM except the routing decision itself.
    settings.conversation_summary_threshold = 0
    settings.execution_summary_threshold = 0
    settings.agent_retrieval_top_k = TOP_K

    predictions, llm_calls, dense_cold = [], {}, {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for size in sizes:
                template = Path(tmp) / f"template_{size}"
                build_template(data, size, template)
                for config in configs:
                    for key, value in CONFIGS[config].items():
                        setattr(settings, key, value)
                    agent_retrieval.rank_bm25 = _no_bm25_fallback if config == "D" else saved_bm25
                    agent_retrieval.clear_retrieval_cache()  # dense: first case of each size is a cold start
                    calls_start = len(recorder.calls)
                    print(f"roster {size} / {CONFIG_LABELS[config]}: {len(cases)} cases ...")
                    for i, case in enumerate(cases):
                        folder = Path(tmp) / f"case_{size}_{config}_{case['id']}"
                        shutil.copytree(template, folder)
                        _use_folder(folder)
                        _write_context(case)
                        busy_ids = _start_busy(case)
                        probe, delegations, replies = {}, [], []
                        undo = _install_probes(probe, delegations, replies)
                        try:
                            if args.retrieval_only:
                                run = _context_only(case, probe)
                            else:
                                run = asyncio.run(_run_case(case, recorder, probe))
                        finally:
                            undo()
                            for request_id in busy_ids:
                                tools_module._EXECUTION_BATCH_MANAGER._pending.pop(request_id, None)
                            forget_agent_working_memories()
                            shutil.rmtree(folder, ignore_errors=True)
                        cold = config == "D" and i == 0
                        if cold:
                            dense_cold[str(size)] = run["retrieval_ms"]
                        row = {"size": size, "config": config, "case_id": case["id"], "type": case["type"],
                               "request": case["request"], "decisions": case["decisions"], "cold_start": cold, **run}
                        if args.retrieval_only:
                            row.update(recall(case["decisions"], run["shown_agents"]))
                        else:
                            if run["api_error"]:
                                print(f"  API error on {case['id']}: {run['api_error']}")
                            row.update(delegations=delegations, **score(case, run, delegations, replies))
                        predictions.append(row)
                    llm_calls[f"{size}/{config}"] = recorder.calls[calls_start:]
    finally:
        interaction_runtime_module.request_chat_completion = recorder.real_call
        agent_retrieval.rank_bm25 = saved_bm25
        for key, value in saved_settings.items():
            setattr(settings, key, value)
        (log_store._execution_agent_logs, roster_module._agent_roster,
         working_memory_log._working_memory_log, conversation_log_module._conversation_log) = saved_stores

    if args.retrieval_only:
        return _save_retrieval_only(predictions, dense_cold, dense_model_load_s, args.out, sizes, configs, cases)

    metrics = {
        "results": aggregate(predictions, llm_calls, prices, dense_cold),
        "run": {"dry_run": args.dry_run, "model": model, "price_per_million_tokens": prices, "top_k": TOP_K,
                "sizes": sizes, "configs": {c: CONFIGS[c] for c in configs}, "cases": [c["id"] for c in cases],
                "dense_model_load_s": dense_model_load_s},
    }
    out = args.out or RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (out / "llm_calls.json").write_text(json.dumps(llm_calls, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_table(metrics["results"], dense_model_load_s)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
