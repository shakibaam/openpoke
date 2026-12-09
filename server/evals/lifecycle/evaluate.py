"""Evaluation 2: end-to-end routing and reactivation with the final solution (15 scenarios).

  A baseline   original OpenPoke: names only, all 50 agents active, original prompt        (earlier baseline)
  D dense      top-5 MiniLM cards, all 50 agents active, improved prompt                    (earlier experiment)
  E proposed   dense_threshold over active + archived agents, MAX_ACTIVE_AGENTS=20,           (final solution)
               30 least recently used agents archived at the start, improved prompt

Per scenario and configuration: copy a prebuilt 50-agent world into a fresh folder, write the scenario's
conversation, then run the real InteractionAgentRuntime: real prompt construction, real MiniLM retrieval,
real send_message_to_agent with name matching, reactivation, capacity check and LRU archiving.
Only the execution is mocked (the routing evaluation's no-op): no email is sent, no external action runs.

Metrics: routing accuracy, reactivation success (E: correct AND the archived agent was reactivated),
redundant creation rate (a new agent where an existing one was required), agent context size
(<active_agents> characters, shown agents, first-call input tokens).

Safety and cost: every finished scenario is saved at once (predictions.jsonl, with its LLM calls);
--resume <folder> skips saved scenarios. OpenRouter 402/429 errors are retried like the summarization
evaluator (up to 3 times, honouring Retry-After), then the run stops cleanly. The run also stops before a
scenario when the spend so far (saved scenarios included) could pass --budget. Tripwires make any
execution-agent run or Gmail/Composio client creation fail and be counted (expected: 0).

Run:
  python -m server.evals.lifecycle.evaluate --dry-run            # fake LLM, everything else real; cost estimate
  python -m server.evals.lifecycle.evaluate --config E           # paid: final solution only
  python -m server.evals.lifecycle.evaluate                      # paid: A, D and E
  python -m server.evals.lifecycle.evaluate --resume results/e2e-<timestamp>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ...agents.execution_agent import batch_manager
from ...agents.execution_agent import runtime as execution_runtime_module
from ...agents.interaction_agent import agent as interaction_agent_module
from ...agents.interaction_agent import runtime as interaction_runtime_module
from ...agents.interaction_agent import tools as tools_module
from ...config import get_settings
from ...openrouter_client import OpenRouterError
from ...services import triggers as triggers_module
from ...services.conversation import log as conversation_log_module
from ...services.conversation.summarization import working_memory_log
from ...services.execution import agent_retrieval, lifecycle, log_store, roster as roster_module
from ...services.execution.summarization import forget_agent_working_memories
from ...services.gmail import client as gmail_client
from ..routing.dataset import NEW
from ..routing.evaluate import (DATASET_PATH, CallRecorder, _install_probes, _load_dense_model, _no_bm25_fallback,
                                _run_case, _use_folder, _write_context, build_template, score)
from ..summarization.evaluate import (DEFAULT_WAIT_S, MAX_RETRIES, MAX_WAIT_S, _RETRY_AFTER, _RETRYABLE,
                                      BudgetExhausted, _cost, fetch_prices)
from .e2e_scenarios import SCENARIOS, TYPES

ROSTER_SIZE = 50
MAX_ACTIVE = 20
THRESHOLD = 0.25  # from calibrate.py (results/calibration/threshold_calibration.json)
TOP_K = 5
CONFIGS = {
    "A": {"agent_retrieval": "off", "delegation_prompt": "original", "agent_name_matching": "exact",
          "max_active_agents": 0},
    "D": {"agent_retrieval": "dense", "delegation_prompt": "improved", "agent_name_matching": "slug",
          "max_active_agents": 0},
    "E": {"agent_retrieval": "dense_threshold", "delegation_prompt": "improved", "agent_name_matching": "slug",
          "max_active_agents": MAX_ACTIVE},
}
LABELS = {"A": "A baseline", "D": "D dense top-5", "E": "E proposed"}
EXPECTED_CALLS_PER_CASE = 5.2  # mean LLM calls per case in the earlier routing pilot (A 5.5, B 4.6, C 5.4)
ESTIMATE_PRICE = {"input": 2.0, "output": 10.0}  # anthropic/claude-sonnet-5.5, USD per 1M tokens
ESTIMATE_OUTPUT_TOKENS = 110  # per call (earlier pilot: ~500-560 output tokens per case)
BUDGET_USD = 4.0
RESERVE_PER_SCENARIO_USD = 0.15  # stop if the next scenario could push the spend past the budget
RESULTS_DIR = Path(__file__).with_name("results")
_TOTAL = re.compile(r'total="(\d+)"')


class RetryingRecorder(CallRecorder):
    """The routing evaluation's recorder plus the summarization evaluator's retry policy.

    InteractionAgentRuntime catches every exception, so a budget stop cannot propagate through it:
    `exhausted` is set instead, and the scenario loop checks it after each scenario."""

    def __init__(self, real_call, dry_run: bool):
        super().__init__(real_call, dry_run)
        self.exhausted: Optional[str] = None

    async def __call__(self, **kwargs):
        for attempt in range(MAX_RETRIES + 1):
            try:
                return await super().__call__(**kwargs)
            except OpenRouterError as exc:
                if not _RETRYABLE.search(str(exc)):
                    raise
                if attempt == MAX_RETRIES:
                    self.exhausted = str(exc)
                    raise BudgetExhausted(str(exc)) from exc
                self.errors.pop()  # retried, so not an error of this scenario
                match = _RETRY_AFTER.search(str(exc))
                wait = min(int(match.group(1)) if match else DEFAULT_WAIT_S, MAX_WAIT_S)
                print(f"  OpenRouter budget/rate limit; waiting {wait}s (retry {attempt + 1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)


EXTERNAL_ATTEMPTS: List[str] = []


def _install_tripwires():
    """Any execution-agent run or Gmail (Composio) client creation fails and is counted. Returns an undo."""
    original_execute = execution_runtime_module.ExecutionAgentRuntime.execute
    original_client = gmail_client._get_composio_client

    async def blocked_execute(self, *args, **kwargs):
        EXTERNAL_ATTEMPTS.append("execution agent")
        raise RuntimeError("external execution is blocked in this evaluation")

    def blocked_client(*args, **kwargs):
        EXTERNAL_ATTEMPTS.append("gmail client")
        raise RuntimeError("Gmail is blocked in this evaluation")

    execution_runtime_module.ExecutionAgentRuntime.execute = blocked_execute
    gmail_client._get_composio_client = blocked_client

    def undo():
        execution_runtime_module.ExecutionAgentRuntime.execute = original_execute
        gmail_client._get_composio_client = original_client

    return undo


def build_world(folder: Path, archive: bool) -> List[str]:
    """The routing dataset's 50-agent world; with archive=True keep the 20 most recently used agents active
    and archive the rest through the real lifecycle (eligibility checks included). Returns archived names."""
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    build_template(data, ROSTER_SIZE, folder)
    if not archive:
        return []
    _use_folder(folder)
    triggers_module._trigger_service = triggers_module.TriggerService(triggers_module.TriggerStore(folder / "triggers.db"))
    roster = roster_module.get_agent_roster()
    by_age = sorted(roster.get_agents(), key=lifecycle.last_used)  # oldest first
    archived = [name for name in by_age[: len(by_age) - MAX_ACTIVE] if lifecycle.archive_agent(name)]
    forget_agent_working_memories()
    return archived


def _capture(payloads: List[dict], section: dict):
    """Record full tool payloads (reactivated, archived_agents) and the rendered <active_agents> section."""
    original_send = tools_module.send_message_to_agent
    original_section = interaction_agent_module._render_active_agents_section

    def send(agent_name, instructions, agent_description=""):
        result = original_send(agent_name, instructions, agent_description)
        payloads.append(dict(result.payload))
        return result

    def render(latest_text):
        text = original_section(latest_text)
        section.setdefault("text", text)
        return text

    tools_module.send_message_to_agent = send
    interaction_agent_module._render_active_agents_section = render

    def undo():
        tools_module.send_message_to_agent = original_send
        interaction_agent_module._render_active_agents_section = original_section

    return undo


def run_scenario(case: dict, config: str, world: Path, tmp: Path, recorder: CallRecorder, archived: List[str]) -> dict:
    folder = tmp / f"case_{config}_{case['id']}"
    shutil.copytree(world, folder)
    _use_folder(folder)
    triggers_module._trigger_service = triggers_module.TriggerService(triggers_module.TriggerStore(folder / "triggers.db"))
    batch_manager._busy_agents = Counter()
    _write_context(case)
    payloads, section, probe, delegations, replies = [], {}, {}, [], []
    undo_capture = _capture(payloads, section)
    undo_probes = _install_probes(probe, delegations, replies)  # wraps the capture: both see every call
    calls_before = len(recorder.calls)
    try:
        run = asyncio.run(_run_case(case, recorder, probe))
    finally:
        undo_probes()
        undo_capture()
        forget_agent_working_memories()
    roster = roster_module.get_agent_roster()
    active_after = len(roster.get_agents())
    shutil.rmtree(folder, ignore_errors=True)

    scored = score(case, run, delegations, replies)
    gold = {n for alt in case["decisions"] if alt != "CLARIFY" for slot in alt for n in slot if n != NEW}
    case_calls = recorder.calls[calls_before:]
    first_call = case_calls[0] if case_calls else {}
    text = section.get("text", "")
    total = _TOTAL.search(text)
    return {
        "config": config, "case_id": case["id"], "type": case["type"], "request": case["request"],
        "decisions": case["decisions"], "gold_archived_at_start": bool(gold & set(archived)),
        **{k: run[k] for k in ["api_error", "runtime_success", "final_response", "llm_calls", "input_tokens",
                               "output_tokens", "llm_latency_s", "retrieval_ms"]},
        "shown_agents": run["shown_agents"],
        "total_agents": int(total.group(1)) if total else run["total_agents"],
        "gold_shown": bool(gold & set(run["shown_agents"])) if gold else None,
        "active_agents_chars": len(text),
        "first_call_input_tokens": first_call.get("input_tokens"),
        "delegations": delegations, "payloads": payloads,
        "reactivated": any(p.get("reactivated") for p in payloads),
        "archived_by_capacity": [n for p in payloads for n in p.get("archived_agents", [])],
        "active_after": active_after,
        **{k: scored[k] for k in ["targets", "asked_question", "outcome", "created_new", "reuse_only"]},
        "calls": case_calls,
    }


def _rate(rows, condition, among=lambda r: True) -> Optional[float]:
    pool = [r for r in rows if among(r) and r["outcome"] != "error"]
    return round(sum(map(condition, pool)) / len(pool), 3) if pool else None


def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def aggregate(rows: List[dict], prices: dict) -> dict:
    calls = [c for r in rows for c in r["calls"]]
    return {
        "scenarios": len(rows),
        "api_errors": sum(r["outcome"] == "error" for r in rows),
        "routing_accuracy": _rate(rows, lambda r: r["outcome"] == "correct"),
        "accuracy_by_type": {t: _rate(rows, lambda r: r["outcome"] == "correct", lambda r, t=t: r["type"] == t)
                             for t in TYPES},
        # E: the archived gold agent was used, and reactivated by the tool
        "reactivation_success": _rate(rows, lambda r: r["outcome"] == "correct" and r["reactivated"],
                                      lambda r: r["gold_archived_at_start"]),
        "redundant_creation_rate": _rate(rows, lambda r: r["created_new"], lambda r: r["reuse_only"]),
        # an existing ACTIVE agent was required (reuse_active, similar_distinct) and was correctly reused
        "correct_reuse_rate": _rate(rows, lambda r: r["outcome"] == "correct",
                                    lambda r: r["type"] in {"reuse_active", "similar_distinct"}),
        # the gold agent is archived at the start (E) or just dormant (A, D): routed to it correctly
        "correct_dormant_or_archived_rate": _rate(rows, lambda r: r["outcome"] == "correct",
                                                  lambda r: r["type"] == "reactivate"),
        "new_agent_correct_rate": _rate(rows, lambda r: r["outcome"] == "correct", lambda r: r["type"] == "new"),
        "gold_agent_shown": _rate(rows, lambda r: bool(r["gold_shown"]), lambda r: r["gold_shown"] is not None),
        "shown_agents_mean": _mean(len(r["shown_agents"]) for r in rows),
        "active_agents_chars_mean": _mean(r["active_agents_chars"] for r in rows),
        "first_call_input_tokens_mean": _mean(r["first_call_input_tokens"] for r in rows),
        "input_tokens_mean": _mean(r["input_tokens"] for r in rows),
        "llm_calls_mean": _mean(r["llm_calls"] for r in rows),
        "max_active_after": max(r["active_after"] for r in rows),
        "mean_active_after": _mean(r["active_after"] for r in rows),
        # supplementary
        "output_tokens_mean": _mean(r["output_tokens"] for r in rows),
        "llm_latency_s_mean": _mean(r["llm_latency_s"] for r in rows),
        "delegations_mean": _mean(len(r["delegations"]) for r in rows),
        "cost_usd": round(_cost(calls, prices), 4),
    }


def estimate_cost(rows: List[dict]) -> float:
    """Paid-run estimate: first-call prompt size x the pilot's calls per case (prompt grows a little per call)."""
    per_case = [(r["first_call_input_tokens"] or 0) * EXPECTED_CALLS_PER_CASE * ESTIMATE_PRICE["input"] / 1e6
                + ESTIMATE_OUTPUT_TOKENS * EXPECTED_CALLS_PER_CASE * ESTIMATE_PRICE["output"] / 1e6 for r in rows]
    return round(sum(per_case) * 1.15, 2)  # +15%: tool results and replies make later calls longer


def _print(results: Dict[str, dict], estimates: Dict[str, float], dry_run: bool) -> None:
    keys = ["routing_accuracy", "redundant_creation_rate", "correct_reuse_rate", "correct_dormant_or_archived_rate",
            "reactivation_success", "new_agent_correct_rate", "gold_agent_shown", "shown_agents_mean",
            "active_agents_chars_mean", "first_call_input_tokens_mean", "max_active_after", "mean_active_after",
            "llm_calls_mean", "input_tokens_mean", "llm_latency_s_mean", "cost_usd", "api_errors"]
    configs = list(results)
    print("\n" + " | ".join(["metric".ljust(30)] + [LABELS[c].ljust(14) for c in configs]))
    print("-" * (33 + 17 * len(configs)))
    for key in keys:
        print(" | ".join([key.ljust(30)] + [str(results[c][key]).ljust(14) for c in configs]))
    for t in TYPES:
        print(" | ".join([f"  accuracy: {t}".ljust(30)] + [str(results[c]["accuracy_by_type"][t]).ljust(14) for c in configs]))
    if dry_run:
        print("\nDry run: the fake LLM always delegates to the first listed agent, so accuracy numbers only check the plumbing.")
        print("Estimated paid-run cost (USD): " + ", ".join(f"{LABELS[c]} ~${estimates[c]}" for c in configs)
              + f" | total ~${round(sum(estimates.values()), 2)}")


def _settings_record(args, model: str) -> dict:
    """What must match for --resume to continue a run (same LLM and evaluation conditions)."""
    return {"dry_run": args.dry_run, "model": model, "threshold": args.threshold, "top_k": TOP_K,
            "max_active_agents_E": MAX_ACTIVE, "roster_size": ROSTER_SIZE, "configs": CONFIGS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", choices=list(CONFIGS))
    parser.add_argument("--case", action="append")
    parser.add_argument("--dry-run", action="store_true", help="fake LLM; retrieval, model and lifecycle are real")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--budget", type=float, default=BUDGET_USD, help="stop before the spend could pass this (USD)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path, help="continue an interrupted run in this folder")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    configs = args.config or list(CONFIGS)
    cases = [c for c in SCENARIOS if not args.case or c["id"] in args.case]
    settings = get_settings()
    if args.dry_run:
        settings.openrouter_api_key = settings.openrouter_api_key or "dry-run"
    elif not settings.openrouter_api_key:
        parser.error("OPENROUTER_API_KEY is not set (or use --dry-run)")
    model = settings.interaction_agent_model
    prices = {model: {"input": 0.0, "output": 0.0}} if args.dry_run else fetch_prices([model])

    # Output folder, settings check and already-saved scenarios (resume)
    out = args.resume or args.out or RESULTS_DIR / (
        "e2e-dry-run" if args.dry_run else "e2e-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    record = _settings_record(args, model)
    settings_file, checkpoint = out / "run_settings.json", out / "predictions.jsonl"
    if args.resume and settings_file.exists():
        if json.loads(settings_file.read_text(encoding="utf-8")) != json.loads(json.dumps(record)):
            parser.error(f"{out} was run with different settings; start a new folder instead")
    elif not args.resume:
        checkpoint.unlink(missing_ok=True)
    settings_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    saved = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()] if checkpoint.exists() else []
    done = {(r["config"], r["case_id"]) for r in saved}
    spent = _cost([c for r in saved for c in r["calls"]], prices)
    if saved:
        print(f"Resuming {out}: {len(done)} scenarios already saved (${spent:.2f} spent)")

    model_load_s = _load_dense_model()
    tracked = [*CONFIGS["A"], "agent_retrieval_top_k", "agent_retrieval_threshold",
               "conversation_summary_threshold", "execution_summary_threshold"]
    saved_settings = {k: getattr(settings, k) for k in tracked}
    saved_stores = (log_store._execution_agent_logs, roster_module._agent_roster,
                    working_memory_log._working_memory_log, conversation_log_module._conversation_log,
                    triggers_module._trigger_service)
    saved_bm25 = agent_retrieval.rank_bm25
    recorder = RetryingRecorder(interaction_runtime_module.request_chat_completion, args.dry_run)
    interaction_runtime_module.request_chat_completion = recorder
    undo_tripwires = _install_tripwires()
    settings.conversation_summary_threshold = 0  # nothing may call an LLM except the routing decision
    settings.execution_summary_threshold = 0
    settings.agent_retrieval_top_k = TOP_K
    settings.agent_retrieval_threshold = args.threshold
    agent_retrieval.rank_bm25 = _no_bm25_fallback  # D and E must use the real dense model

    stop, worlds = None, {}
    try:
        with tempfile.TemporaryDirectory() as tmp, checkpoint.open("a", encoding="utf-8") as f:
            for lifecycle_on in {CONFIGS[c]["max_active_agents"] > 0 for c in configs}:
                folder = Path(tmp) / f"world_{'lifecycle' if lifecycle_on else 'all_active'}"
                worlds[lifecycle_on] = (folder, build_world(folder, archive=lifecycle_on))
            for config in configs:
                todo = [c for c in cases if (config, c["id"]) not in done]
                if not todo:
                    continue
                for key, value in CONFIGS[config].items():
                    setattr(settings, key, value)
                agent_retrieval.clear_retrieval_cache()
                world, archived = worlds[CONFIGS[config]["max_active_agents"] > 0]
                print(f"{LABELS[config]}: {len(todo)} scenarios ...")
                for case in todo:
                    if spent + RESERVE_PER_SCENARIO_USD > args.budget:
                        stop = f"budget: ${spent:.2f} spent of ${args.budget:.2f}"
                        break
                    row = run_scenario(case, config, world, Path(tmp), recorder, archived)
                    spent += _cost(row["calls"], prices)
                    if recorder.exhausted:
                        stop = f"OpenRouter still refuses after {MAX_RETRIES} retries ({recorder.exhausted[:120]})"
                        break
                    if row["api_error"]:  # not saved: --resume runs it again
                        print(f"  API error on {case['id']} (not saved): {row['api_error'][:160]}")
                        continue
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")  # saved at once
                    f.flush()
                    saved.append(row)
                    print(f"  {case['id']}: {row['outcome']} (${spent:.2f} so far)")
                if stop:
                    break
    finally:
        undo_tripwires()
        interaction_runtime_module.request_chat_completion = recorder.real_call
        agent_retrieval.rank_bm25 = saved_bm25
        for key, value in saved_settings.items():
            setattr(settings, key, value)
        (log_store._execution_agent_logs, roster_module._agent_roster, working_memory_log._working_memory_log,
         conversation_log_module._conversation_log, triggers_module._trigger_service) = saved_stores
        batch_manager._busy_agents = Counter()

    if EXTERNAL_ATTEMPTS:
        print(f"WARNING: {len(EXTERNAL_ATTEMPTS)} blocked external action attempts: {EXTERNAL_ATTEMPTS[:5]}")
    if stop:
        print(f"\nStopped safely ({stop}). {len(saved)} scenarios saved in {out}.")
        print(f"Resume with: python -m server.evals.lifecycle.evaluate --resume {out}")
        raise SystemExit(1)

    case_ids = {c["id"] for c in cases}
    rows = [r for r in saved if r["config"] in configs and r["case_id"] in case_ids]
    missing = len(configs) * len(cases) - len(rows)
    if missing:
        print(f"\n{missing} scenario(s) not saved (API errors). Re-run with --resume {out} to retry them.")
    ran = [c for c in configs if any(r["config"] == c for r in rows)]
    results = {c: aggregate([r for r in rows if r["config"] == c], prices) for c in ran}
    estimates = {c: estimate_cost([r for r in rows if r["config"] == c]) for c in ran}
    (out / "metrics.json").write_text(json.dumps({
        "results": results,
        "run": {**record, "prices": prices, "scenarios": [c["id"] for c in cases],
                "archived_at_start_E": worlds.get(True, (None, []))[1], "dense_model_load_s": model_load_s,
                "external_action_attempts": len(EXTERNAL_ATTEMPTS),
                "total_cost_usd": round(_cost([c for r in rows for c in r["calls"]], prices), 4),
                "estimated_paid_cost_usd": estimates if args.dry_run else None},
    }, indent=2), encoding="utf-8")
    _print(results, estimates, args.dry_run)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
