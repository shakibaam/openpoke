"""Evaluate execution-history summarization against the original full-history baseline.

For each scenario and each configuration:
  baseline  execution summarization off  -> prompt = full execution log (original OpenPoke)
  proposed  execution summarization on   -> prompt = saved summary + log entries after last_index
1. Write the scenario's log entries into a temporary log store (with the dataset's timestamps).
2. proposed only: run the real summarizer until it has nothing left to do (simulates the
   background worker catching up); record history and summary size after each step.
3. Ask every question with the real execution-agent system prompt and NO tools.
4. Score answers by exact match after normalisation.

Run:
  python -m server.evals.summarization.evaluate --dry-run                       # fake LLM, no network
  python -m server.evals.summarization.evaluate --scenario sarah_q3_report      # pilot, real LLM
  python -m server.evals.summarization.evaluate                                 # all scenarios
  python -m server.evals.summarization.evaluate --resume results/<timestamp>    # finish an interrupted run
  python -m server.evals.summarization.evaluate --report results/<timestamp>    # re-print a saved run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
import time

import httpx
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ...agents.execution_agent import runtime as runtime_module
from ...agents.execution_agent.agent import ExecutionAgent
from ...agents.execution_agent.runtime import ExecutionAgentRuntime
from ...config import get_settings
from ...openrouter_client import OpenRouterError
from ...services.conversation.summarization import summarizer as summarizer_module
from ...services.execution import log_store
from ...services.execution.summarization import get_agent_working_memory, summarize_agent
from .dataset import ENTRIES_PER_REQUEST, QUESTION_TYPES, to_log_entries

DATASET_PATH = Path(__file__).with_name("scenarios.json")
RESULTS_DIR = Path(__file__).with_name("results")
CONFIGS = {"baseline": 0, "proposed": 40}  # execution_summary_threshold (0 = disabled)
HISTORY_MARKER = "# Execution History\n\n"

QUESTION_PROMPT = """Answer the question using only your execution history above. Do not call tools.
Reply with JSON only, exactly like {{"answer": "..."}}.
Answer format: {answer_format}.
If the history does not contain the answer, reply {{"answer": "UNKNOWN"}}.

Question: {question}"""


# ---------------------------------------------------------------- LLM call recording

MAX_RETRIES = 3          # per LLM call, for temporary budget / rate-limit errors
DEFAULT_WAIT_S = 60      # when the error does not say how long to wait
MAX_WAIT_S = 300
_RETRYABLE = re.compile(r"\((402|429)\)")                     # "OpenRouter request failed (402): ..."
_RETRY_AFTER = re.compile(r"Retry-After['\"]?\s*:\s*['\"]?(\d+)")  # OpenRouter puts it in the error body


class BudgetExhausted(Exception):
    """OpenRouter still refuses after MAX_RETRIES (not enough credits): stop and resume later.

    Not an OpenRouterError on purpose, so it is never scored as a wrong answer or retried again by the summarizer."""


class CallRecorder:
    """Wraps request_chat_completion to record tokens and latency of every LLM call."""

    def __init__(self, real_call, dry_run: bool):
        self.real_call = real_call
        self.dry_run = dry_run
        self.calls: List[dict] = []
        self.purpose = "unknown"

    async def _fake_call(self, **kwargs):
        return _fake_response(self.purpose, kwargs)

    async def __call__(self, **kwargs):
        call = self._fake_call if self.dry_run else self.real_call
        for attempt in range(MAX_RETRIES + 1):
            started = time.perf_counter()
            try:
                response = await call(**kwargs)
                break
            except OpenRouterError as exc:
                if not _RETRYABLE.search(str(exc)):
                    raise
                if attempt == MAX_RETRIES:
                    raise BudgetExhausted(str(exc)) from exc
                match = _RETRY_AFTER.search(str(exc))
                wait = min(int(match.group(1)) if match else DEFAULT_WAIT_S, MAX_WAIT_S)
                print(f"  OpenRouter budget/rate limit; waiting {wait}s (retry {attempt + 1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
        latency = time.perf_counter() - started  # last (successful) attempt only
        usage = response.get("usage") or {}
        self.calls.append({
            "purpose": self.purpose,
            "model": kwargs.get("model"),
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "latency_s": round(latency, 3),
        })
        return response


def _fake_response(purpose: str, kwargs: dict) -> dict:
    """Dry run: deterministic answers and token counts estimated as characters / 4."""
    prompt_chars = len(kwargs.get("system") or "") + sum(len(m["content"]) for m in kwargs["messages"])
    content = "Dry-run summary." if purpose == "summarization" else '{"answer": "UNKNOWN"}'
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_chars // 4, "completion_tokens": len(content) // 4},
    }


def fetch_prices(models: List[str]) -> Dict[str, Dict[str, float]]:
    """USD per million tokens for each model, from OpenRouter's public model list (no API key needed)."""
    response = httpx.get("https://openrouter.ai/api/v1/models", timeout=30)
    response.raise_for_status()
    listed = {m["id"]: m["pricing"] for m in response.json()["data"]}
    missing = [m for m in models if m not in listed]
    if missing:
        raise SystemExit(f"Model(s) not available on OpenRouter: {', '.join(missing)}")
    return {
        m: {"input": float(listed[m]["prompt"]) * 1e6, "output": float(listed[m]["completion"]) * 1e6}
        for m in models
    }


def _cost(calls: List[dict], prices: Dict[str, Dict[str, float]]) -> float:
    """USD, using each call's own model price (per million tokens)."""
    return sum(
        c["input_tokens"] * prices[c["model"]]["input"] + c["output_tokens"] * prices[c["model"]]["output"]
        for c in calls
    ) / 1_000_000


# ---------------------------------------------------------------- scoring

def _normalize(value) -> str:
    text = str(value).strip().strip("\"'`").strip().rstrip(".").strip()
    return re.sub(r"\s+", " ", text).lower()


def parse_answer(content: str) -> str:
    """Take the "answer" field of the first JSON object in the reply; fall back to the raw text."""
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if match:
        try:
            return str(json.loads(match.group(0)).get("answer", ""))
        except (json.JSONDecodeError, AttributeError):
            pass
    return (content or "").strip()


def score(question: dict, prediction: str) -> str:
    """correct | abstained | incorrect. Exact match after normalisation (no substring matching)."""
    predicted, gold = _normalize(prediction), _normalize(question["answer"])
    if predicted == gold:
        return "correct"  # includes UNKNOWN for unanswerable questions
    if predicted == "unknown":
        return "abstained"
    return "incorrect"


# ---------------------------------------------------------------- one scenario, one configuration

def _history(agent_name: str) -> str:
    prompt = ExecutionAgent(agent_name).build_system_prompt_with_history()
    return prompt.split(HISTORY_MARKER, 1)[1] if HISTORY_MARKER in prompt else ""


def _write_logs(scenario: dict) -> None:
    """Write the scenario through the real log store, using each request's dataset timestamp."""
    logs = log_store.get_execution_agent_logs()
    original_clock = log_store.now_in_user_timezone
    try:
        for request in scenario["requests"]:
            log_store.now_in_user_timezone = lambda fmt=None, ts=request["timestamp"]: ts
            for tag, payload in to_log_entries(request):
                logs._append(scenario["agent_name"], tag, payload)
    finally:
        log_store.now_in_user_timezone = original_clock


async def _summarize_until_done(agent_name: str, recorder: CallRecorder) -> List[dict]:
    steps = []
    recorder.purpose = "summarization"
    while True:
        calls_before = len(recorder.calls)
        if not await summarize_agent(agent_name):
            break
        state = get_agent_working_memory(agent_name).load_summary_state()
        call = recorder.calls[calls_before]
        steps.append({
            "step": len(steps) + 1,
            "last_index": state.last_index,
            "summary_chars": len(state.summary_text),
            "history_chars": len(_history(agent_name)),
            "input_tokens": call["input_tokens"],
            "output_tokens": call["output_tokens"],
            "latency_s": call["latency_s"],
        })
    return steps


async def _ask(agent_name: str, question: dict, recorder: CallRecorder) -> dict:
    runtime = ExecutionAgentRuntime(agent_name)
    system_prompt = runtime.agent.build_system_prompt_with_history()
    content = QUESTION_PROMPT.format(answer_format=question["answer_format"], question=question["question"])
    recorder.purpose = "question"
    calls_before = len(recorder.calls)
    try:
        response = await runtime._make_llm_call(system_prompt, [{"role": "user", "content": content}], with_tools=False)
        raw = (response.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        error = None
    except BudgetExhausted:
        raise  # stop the whole run; this question is asked again on --resume
    except Exception as exc:  # API failure: recorded as "error", never scored as a wrong prediction
        raw, error = "", str(exc)
        print(f"  API error on {question['id']}: {error}")
    prediction = parse_answer(raw)
    call = recorder.calls[calls_before] if len(recorder.calls) > calls_before else {}
    outcome = score(question, prediction) if error is None else "error"
    return {
        "question_id": question["id"],
        "type": question["type"],
        "answerable": question["answerable"],
        "question": question["question"],
        "gold": question["answer"],
        "prediction": prediction,
        "raw_reply": raw,
        "outcome": outcome,
        "stale": question.get("stale_answer") is not None
        and _normalize(prediction) == _normalize(question["stale_answer"]),
        "error": error,
        "input_tokens": call.get("input_tokens", 0),
        "output_tokens": call.get("output_tokens", 0),
        "latency_s": call.get("latency_s", 0.0),
    }


def _fact_retention(scenario: dict, history: str, summary: str, last_index: int) -> List[dict]:
    """in_prompt: the fact's exact value appears anywhere in the prompt history.
    in_summary: it appears in the summary itself (a value can also reappear in a later raw entry).
    Region: 'old' if its request was summarized in the proposed run (entries <= last_index), else 'recent'.
    Both configurations use the proposed run's last_index, so regions match."""
    rows = []
    for fact in scenario["facts"]:
        last_entry = fact["request_no"] * ENTRIES_PER_REQUEST - 1
        rows.append({
            "fact_id": fact["id"],
            "value": fact["value"],
            "region": "old" if last_entry <= last_index else "recent",
            "in_prompt": fact["value"] in history,
            "in_summary": fact["value"] in summary,
        })
    return rows


def run_config(scenario: dict, config: str, recorder: CallRecorder) -> dict:
    settings = get_settings()
    original = (log_store._execution_agent_logs, settings.execution_summary_threshold)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(Path(tmp))
            settings.execution_summary_threshold = CONFIGS[config]
            _write_logs(scenario)  # no event loop running: the background scheduler stays idle
            agent = scenario["agent_name"]
            history_before = len(_history(agent))

            async def run():
                steps = await _summarize_until_done(agent, recorder) if config == "proposed" else []
                answers = [await _ask(agent, q, recorder) for q in scenario["questions"]]
                return steps, answers

            steps, answers = asyncio.run(run())
            history = _history(agent)
            state = get_agent_working_memory(agent).load_summary_state()
            last_index = state.last_index if config == "proposed" else -1
            return {
                "scenario": scenario["id"],
                "config": config,
                "history_chars_before_summarization": history_before,
                "history_chars": len(history),
                "summary_chars": len(state.summary_text) if config == "proposed" else 0,
                "summary": state.summary_text if config == "proposed" else "",
                "last_index": last_index,
                "summarization_steps": steps,
                "answers": answers,
                "history": history,
            }
        finally:
            log_store._execution_agent_logs, settings.execution_summary_threshold = original


# ---------------------------------------------------------------- aggregation

def _rates(answers: List[dict]) -> dict:
    """Rates over answers the model actually gave; API errors are counted separately, not as wrong."""
    errors = sum(a["outcome"] == "error" for a in answers)
    answers = [a for a in answers if a["outcome"] != "error"]
    n = len(answers)
    count = lambda outcome: sum(a["outcome"] == outcome for a in answers)  # noqa: E731
    return {
        "n": n,
        "api_errors": errors,
        "accuracy": round(count("correct") / n, 3) if n else None,
        "incorrect_rate": round(count("incorrect") / n, 3) if n else None,
        "abstention_rate": round(count("abstained") / n, 3) if n else None,
        "stale_answers": sum(a["stale"] for a in answers),
    }


def aggregate(results: List[dict], recorder_calls: Dict[str, List[dict]], prices: Dict[str, Dict[str, float]]) -> dict:
    metrics = {}
    for config in CONFIGS:
        runs = [r for r in results if r["config"] == config]
        answers = [a for r in runs for a in r["answers"]]
        answerable = [a for a in answers if a["answerable"]]
        unanswerable = [a for a in answers if not a["answerable"]]
        retention, in_summary = defaultdict(list), defaultdict(list)
        for r in runs:
            for row in r["fact_retention"]:
                retention[row["region"]].append(row["in_prompt"])
                in_summary[row["region"]].append(row["in_summary"])
        calls = recorder_calls[config]
        q_calls = [c for c in calls if c["purpose"] == "question"]
        s_calls = [c for c in calls if c["purpose"] == "summarization"]
        q_cost, s_cost = _cost(q_calls, prices), _cost(s_calls, prices)
        all_facts = [row["in_prompt"] for r in runs for row in r["fact_retention"]]
        overall = _rates(answers)
        metrics[config] = {
            "scenarios": len(runs),
            "overall": {
                "fact_retention": round(sum(all_facts) / len(all_facts), 3) if all_facts else None,
                "accuracy": overall["accuracy"],  # all questions; UNKNOWN is correct for unanswerable ones
                "questions": overall["n"],
                "api_errors": overall["api_errors"],
            },
            "history_chars_mean": round(sum(r["history_chars"] for r in runs) / len(runs)),
            "summary_chars_mean": round(sum(r["summary_chars"] for r in runs) / len(runs)),
            "fact_retention": {
                region: round(sum(v) / len(v), 3) for region, v in sorted(retention.items())
            },
            "fact_in_summary": {
                region: round(sum(v) / len(v), 3) for region, v in sorted(in_summary.items())
            },
            "answerable": _rates(answerable),
            "unanswerable": {
                "n": _rates(unanswerable)["n"],
                "api_errors": _rates(unanswerable)["api_errors"],
                "correct_abstention_rate": _rates(unanswerable)["accuracy"],
                "hallucination_rate": _rates(unanswerable)["incorrect_rate"],
            },
            "by_type": {t: _rates([a for a in answers if a["type"] == t]) for t in QUESTION_TYPES},
            "questions": {
                "calls": len(q_calls),
                "input_tokens": sum(c["input_tokens"] for c in q_calls),
                "output_tokens": sum(c["output_tokens"] for c in q_calls),
                "input_tokens_mean": round(sum(c["input_tokens"] for c in q_calls) / max(len(q_calls), 1)),
                "latency_s_mean": round(sum(c["latency_s"] for c in q_calls) / max(len(q_calls), 1), 3),
                "cost_usd": round(q_cost, 4),
            },
            "summarization": {
                "calls": len(s_calls),
                "input_tokens": sum(c["input_tokens"] for c in s_calls),
                "output_tokens": sum(c["output_tokens"] for c in s_calls),
                "latency_s_total": round(sum(c["latency_s"] for c in s_calls), 3),
                "cost_usd": round(s_cost, 4),
            },
            "total_cost_usd": round(q_cost + s_cost, 4),
            "cost_per_question_usd": round((q_cost + s_cost) / max(len(q_calls), 1), 5),
        }
    base, prop = metrics["baseline"], metrics["proposed"]
    metrics["comparison"] = {
        "history_chars_reduction": _reduction(base["history_chars_mean"], prop["history_chars_mean"]),
        "question_input_tokens_reduction": _reduction(base["questions"]["input_tokens"], prop["questions"]["input_tokens"]),
        "total_cost_change": _reduction(base["total_cost_usd"], prop["total_cost_usd"]),
    }
    return metrics


def _reduction(before: float, after: float) -> Optional[float]:
    return round(1 - after / before, 3) if before else None


def _change(before, after) -> str:
    """Relative change, e.g. -48.7%; n/a when the baseline is 0."""
    return f"{(after - before) / before * 100:+.1f}%" if before else "n/a"


def _print_table(metrics: dict) -> None:
    """Main results only; every detailed metric stays in metrics.json."""
    base, prop = metrics["baseline"], metrics["proposed"]
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    pp = lambda b, a: "n/a" if None in (b, a) else f"{(a - b) * 100:+.1f} pp"  # noqa: E731
    sections = [
        ("Main results", [
            ("Fact retention", pct, pp, lambda m: m["overall"]["fact_retention"]),
            (f"Answer accuracy ({prop['overall']['questions']} q)", pct, pp, lambda m: m["overall"]["accuracy"]),
            ("History size (chars, mean)", "{:,}".format, _change, lambda m: m["history_chars_mean"]),
        ]),
    ]
    print(f"\n{'':<30}{'Baseline':>12}{'Proposed':>12}{'Change':>12}")
    for title, rows in sections:
        print(title)
        for label, fmt, change, get in rows:
            b, a = get(base), get(prop)
            print(f"  {label:<28}{fmt(b):>12}{fmt(a):>12}{change(b, a):>12}")
    errors = {c: metrics[c]["overall"]["api_errors"] for c in ("baseline", "proposed")}
    if any(errors.values()):
        print(f"API errors (excluded from accuracy): baseline {errors['baseline']}, proposed {errors['proposed']}")
    print("Detailed metrics (tokens, latency, cost, by region, by question type, steps): metrics.json")


def report(folder: Path) -> None:
    """Recompute metrics.json and print the table from a saved run, without any LLM calls."""
    runs = json.loads((folder / "runs.json").read_text(encoding="utf-8"))
    calls = json.loads((folder / "llm_calls.json").read_text(encoding="utf-8"))
    saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    predictions = [json.loads(line) for line in (folder / "predictions.jsonl").open(encoding="utf-8")]
    for r in runs:
        r["answers"] = [p for p in predictions if (p["scenario"], p["config"]) == (r["scenario"], r["config"])]
    metrics = aggregate(runs, calls, saved["run"]["price_per_million_tokens"])
    metrics["run"] = saved["run"]
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_table(metrics)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", action="append", help="scenario id (repeatable); default: all")
    parser.add_argument("--dry-run", action="store_true", help="fake LLM, no network calls")
    parser.add_argument("--out", type=Path, help="output folder (default: results/<timestamp>)")
    parser.add_argument("--report", type=Path, help="re-print the table of a saved results folder (no LLM calls)")
    parser.add_argument("--resume", type=Path, help="continue an interrupted run in this folder, skipping finished runs")
    args = parser.parse_args()
    if args.report:
        return report(args.report)

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.scenario:
        unknown = set(args.scenario) - {s["id"] for s in dataset}
        if unknown:
            parser.error(f"unknown scenario(s): {', '.join(sorted(unknown))}")
        dataset = [s for s in dataset if s["id"] in args.scenario]

    settings = get_settings()
    if args.dry_run:
        settings.openrouter_api_key = settings.openrouter_api_key or "dry-run"
    elif not settings.openrouter_api_key:
        parser.error("OPENROUTER_API_KEY is not set (or use --dry-run)")

    # Models come from settings (.env); prices come from OpenRouter, which also checks the IDs exist.
    models = sorted({settings.execution_agent_model, settings.summarizer_model})
    if args.dry_run:
        prices = {m: {"input": 0.0, "output": 0.0} for m in models}
    else:
        prices = fetch_prices(models)
    print(f"execution model: {settings.execution_agent_model} | summarizer model: {settings.summarizer_model}")
    print(f"prices (USD per 1M tokens): {prices}")

    # Every finished (config, scenario) run is appended to completed_runs.jsonl; --resume skips those.
    out = args.resume or args.out or RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    run_settings = {"dry_run": args.dry_run, "execution_agent_model": settings.execution_agent_model,
                    "summarizer_model": settings.summarizer_model, "threshold": CONFIGS["proposed"],
                    "tail_size": settings.execution_summary_tail_size}
    settings_file, checkpoint = out / "run_settings.json", out / "completed_runs.jsonl"
    if args.resume and settings_file.exists() and json.loads(settings_file.read_text()) != run_settings:
        parser.error(f"{out} was run with different settings: {settings_file.read_text()}")
    settings_file.write_text(json.dumps(run_settings, indent=2), encoding="utf-8")
    done = {}
    if checkpoint.exists():
        for line in checkpoint.open(encoding="utf-8"):
            saved = json.loads(line)
            done[(saved["run"]["config"], saved["run"]["scenario"])] = saved

    recorder = CallRecorder(summarizer_module.request_chat_completion, args.dry_run)
    originals = (summarizer_module.request_chat_completion, runtime_module.request_chat_completion)
    summarizer_module.request_chat_completion = recorder
    runtime_module.request_chat_completion = recorder
    try:
        for config in CONFIGS:
            for scenario in dataset:
                if (config, scenario["id"]) in done:
                    print(f"skipping {scenario['id']} / {config} (already done)")
                    continue
                print(f"running {scenario['id']} / {config} ...")
                start = len(recorder.calls)
                saved = {"run": run_config(scenario, config, recorder), "calls": recorder.calls[start:]}
                with checkpoint.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(saved, ensure_ascii=False) + "\n")
                done[(config, scenario["id"])] = saved
    except BudgetExhausted as exc:
        print(f"\nStopped: OpenRouter still refuses after {MAX_RETRIES} retries ({str(exc)[:120]}...).")
        print(f"{len(done)} finished runs are saved. Add credits, then: --resume {out}")
        raise SystemExit(1)
    finally:
        summarizer_module.request_chat_completion, runtime_module.request_chat_completion = originals

    keys = [(config, scenario["id"]) for config in CONFIGS for scenario in dataset]
    results = [done[key]["run"] for key in keys]
    calls = {config: [c for key in keys if key[0] == config for c in done[key]["calls"]] for config in CONFIGS}

    by_id = {s["id"]: s for s in dataset}
    proposed_last_index = {r["scenario"]: r["last_index"] for r in results if r["config"] == "proposed"}
    for r in results:
        r["fact_retention"] = _fact_retention(
            by_id[r["scenario"]], r["history"], r["summary"], proposed_last_index[r["scenario"]]
        )

    metrics = aggregate(results, calls, prices)
    metrics["run"] = {
        "dry_run": args.dry_run,
        "scenarios": [s["id"] for s in dataset],
        "execution_agent_model": settings.execution_agent_model,
        "summarizer_model": settings.summarizer_model,
        "execution_summary_threshold": CONFIGS["proposed"],
        "execution_summary_tail_size": settings.execution_summary_tail_size,
        "price_per_million_tokens": prices,
    }

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            for a in r["answers"]:
                f.write(json.dumps({"scenario": r["scenario"], "config": r["config"], **a}, ensure_ascii=False) + "\n")
    runs = [{k: v for k, v in r.items() if k != "answers"} for r in results]
    (out / "runs.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "llm_calls.json").write_text(json.dumps(calls, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _print_table(metrics)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
