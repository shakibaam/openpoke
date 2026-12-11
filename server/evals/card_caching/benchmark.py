"""AgentCard caching benchmark: A (embedding cache only) vs B (card history cache + embedding cache).

Offline: no LLM calls. Retrieval runs through the real select_agents() in dense_threshold mode on synthetic
agents in a temporary folder (server/data is never touched). Embeddings come from a deterministic hashing
encoder by default, or the real MiniLM model with --real-model.

Both configurations get a byte-identical copy of the same dataset and the same request sequence.

Usage (from the repository root):
    python -m server.evals.card_caching.benchmark --out server/evals/card_caching/results/offline
    python -m server.evals.card_caching.benchmark --real-model --sizes 200,1000 --entries 40 \
        --out server/evals/card_caching/results/minilm
    python -m server.evals.card_caching.benchmark --baseline linear-roster \
        --out server/evals/card_caching/results/roster_index
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import shutil
import statistics
import tempfile
import time
import tracemalloc
import zlib
from functools import partial
from pathlib import Path
from typing import Dict, List

import numpy as np

from ...config import get_settings
from ...services.conversation.summarization import SummaryState
from ...services.conversation.summarization.working_memory_log import WorkingMemoryLog
from ...services.execution import agent_cards, agent_retrieval, log_store, roster, summarization
from ...services.execution.agent_retrieval import DenseRanker, select_agents

ACTIVE = 20                      # MAX_ACTIVE_AGENTS in the evaluated solution
TOPICS = ["invoice", "flight", "hotel", "dentist", "contract", "newsletter", "report", "payroll", "visa",
          "insurance", "lease", "refund", "interview", "conference", "subscription", "tax", "delivery",
          "warranty", "mortgage", "school", "vet", "gym", "parking", "utility", "charity", "wedding",
          "passport", "loan", "pension", "repair", "license", "recital", "audit", "grant", "shipment",
          "reunion", "workshop", "dividend", "permit", "tuition"]
TIMESTAMP = "2026-12-01 10:00:00"
SUMMARY_AFTER = 48               # threshold 40 + tail 8: agents with this many entries have a summary


# ---------------------------------------------------------------- dataset


def agent_name(i: int) -> str:
    return f"Agent {i:05d} {TOPICS[i % len(TOPICS)]}"


def request_text(i: int, j: int, extra: str = "") -> str:
    topic = TOPICS[i % len(TOPICS)]
    text = f"{extra}{topic} task {j} for proj{i}: check the proj{i} {topic} details and report back"
    return (text + " with dates, names and amounts") [:200]


def entry_lines(i: int, entries: int) -> List[tuple]:
    out = []
    for j in range(entries):
        kind = j % 4
        if kind == 0:
            out.append(("agent_request", request_text(i, j)))
        elif kind == 1:
            out.append(("agent_action", f"Calling task_email_search with: {{\"query\": \"proj{i} {j}\"}}"[:200]))
        elif kind == 2:
            out.append(("tool_response", ("task_email_search: " + f"message {j} about proj{i} " * 40)[:500]))
        else:
            out.append(("agent_response", f"Done with step {j} for proj{i}."))
    return out


def line(tag: str, payload: str) -> str:
    return f'<{tag} timestamp="{TIMESTAMP}">{log_store._encode_payload(payload)}</{tag}>\n'


def build_dataset(folder: Path, n: int, entries: int) -> None:
    """n agents, the last ACTIVE active and the rest archived; .log plus a .memory file like the app writes."""
    folder.mkdir(parents=True)
    agents = []
    for i in range(n):
        name = agent_name(i)
        slug = log_store._slugify(name)
        rows = entry_lines(i, entries)
        (folder / f"{slug}.log").write_text("".join(line(t, p) for t, p in rows), encoding="utf-8")
        summarized = entries >= SUMMARY_AFTER
        state = SummaryState(
            summary_text=(f"- Agent for proj{i} {TOPICS[i % len(TOPICS)]} tasks. " * 30)[:1000] if summarized else "",
            last_index=entries - 9 if summarized else -1,
            updated_at=None,
            unsummarized_entries=[],
        )
        memory = WorkingMemoryLog(folder / f"{slug}.memory")
        memory.write_summary_state(state)
        with (folder / f"{slug}.memory").open("a", encoding="utf-8") as handle:
            for t, p in rows[-8:] if summarized else rows:
                handle.write(line(t, p))
        agents.append({"name": name, "description": "", "status": "active" if i >= n - ACTIVE else "archived"})
    (folder / "roster.json").write_text(json.dumps(agents), encoding="utf-8")


def use_dataset(folder: Path) -> None:
    """Point the app's singletons at the folder and drop every in-process cache."""
    log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(folder)
    roster._agent_roster = roster.AgentRoster(folder / "roster.json")
    summarization.forget_agent_working_memories()
    agent_cards.clear_card_cache()


def append_history(i: int, step: int) -> None:
    """A new request + response for agent i, in the .log and the .memory mirror (fixed timestamp)."""
    name = agent_name(i)
    path = log_store.get_execution_agent_logs()._log_path(name)
    memory = summarization.get_agent_working_memory(name)
    for tag, payload in [("agent_request", request_text(i, 10_000 + step, extra=f"update{step} ")),
                         ("agent_response", f"Update {step} done for proj{i}.")]:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line(tag, payload))
        memory.append_entry(tag, payload, TIMESTAMP)


# ---------------------------------------------------------------- instrumentation


class Counters:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.cards = self.rebuilds = self.log_reads = self.memory_reads = self.embeddings = 0


COUNT = Counters()


def install_counters() -> None:
    store_cls, memory_cls = log_store.ExecutionAgentLogStore, WorkingMemoryLog
    iter_entries, load_state = store_cls.iter_entries, memory_cls.load_summary_state
    read_history, build_card = agent_cards._read_history, agent_cards.build_card

    def counting_iter(self, name):
        COUNT.log_reads += 1
        return iter_entries(self, name)

    def counting_load(self):
        COUNT.memory_reads += 1
        return load_state(self)

    def counting_read(name):
        COUNT.rebuilds += 1
        return read_history(name)

    def counting_build(name, busy_names=frozenset(), cached=True):
        COUNT.cards += 1
        return build_card(name, busy_names, cached)

    store_cls.iter_entries, memory_cls.load_summary_state = counting_iter, counting_load
    agent_cards._read_history, agent_cards.build_card = counting_read, counting_build


def hashing_encoder(texts: List[str]) -> np.ndarray:
    """Deterministic bag of words hashed into 384 dimensions (same size as MiniLM)."""
    out = np.zeros((len(texts), 384))
    for row, text in enumerate(texts):
        for token in agent_retrieval._tokens(text):
            out[row, zlib.crc32(token.encode()) % 384] += 1
    return out


def make_encoder(real: bool):
    if real:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(agent_retrieval.DENSE_MODEL)
        model.encode(["warm up"], show_progress_bar=False)
        base = lambda texts: model.encode(texts, show_progress_bar=False)
    else:
        base = hashing_encoder

    def counting(texts):
        COUNT.embeddings += len(texts)
        return base(texts)

    return counting


# ---------------------------------------------------------------- configurations

BASELINES = {
    "no-card-cache": "A = embedding cache only, B = + card cache",
    "linear-roster": "A = card cache + linear roster lookups (before the roster index), B = card cache + roster index",
}
BASELINE = "no-card-cache"
_INDEXED = (roster.AgentRoster.get_status, roster.AgentRoster.get_description)


def _linear_get_status(self, agent_name):
    """AgentRoster.get_status before the name index (first match in the ordered list)."""
    for agent in self._agents:
        if agent["name"] == agent_name:
            return agent["status"]
    return None


def _linear_get_description(self, agent_name):
    for agent in self._agents:
        if agent["name"] == agent_name:
            return agent.get("description", "")
    return ""


def configure(config: str) -> None:
    """A is the baseline chosen with --baseline; B is the current code."""
    no_card_cache = config == "A" and BASELINE == "no-card-cache"
    linear = config == "A" and BASELINE == "linear-roster"
    agent_retrieval.build_cards = partial(agent_cards.build_cards, cached=False) if no_card_cache else agent_cards.build_cards
    roster.AgentRoster.get_status, roster.AgentRoster.get_description = (
        (_linear_get_status, _linear_get_description) if linear else _INDEXED)


# ---------------------------------------------------------------- workloads


def query_for(i: int) -> str:
    return f"follow up on the proj{i} {TOPICS[i % len(TOPICS)]}"


def run_request(config: str, query: str, target: int, busy: set, workload: str, records: list, logged: list) -> None:
    COUNT.reset()
    logged.clear()
    start = time.perf_counter()
    selected, total = select_agents(query, busy)
    latency = time.perf_counter() - start
    fingerprint = hashlib.sha1(repr(selected).encode()).hexdigest()
    records.append({
        "config": config, "workload": workload, "latency_ms": latency * 1000,
        "cards": COUNT.cards, "rebuilds": COUNT.rebuilds, "log_reads": COUNT.log_reads,
        "memory_reads": COUNT.memory_reads,
        "embeddings": max(COUNT.embeddings - 1, 0),  # minus the query embedding
        "selected": [[name, score] for name, score in logged[0]] if logged else [],
        "cards_fingerprint": fingerprint, "target": agent_name(target),
        "target_found": agent_name(target) in [c.name for c in selected], "total": total,
    })


def workload_plan(n: int, repeats: int, seed: int = 7) -> List[dict]:
    """The same request sequence for both configurations."""
    rng = random.Random(seed)
    archived = list(range(n - ACTIVE))
    # cold: in-process caches (cards, embeddings, working-memory objects) cleared before each request
    plan = [{"workload": "cold", "target": rng.randrange(n), "clear": True} for _ in range(max(3, repeats // 2))]
    plan += [{"workload": "warm", "target": rng.randrange(n)} for _ in range(repeats)]
    for pct in (1, 5, 10):
        for _ in range(repeats):
            plan.append({"workload": f"update_{pct}pct", "target": rng.randrange(n),
                         "update": rng.sample(range(n), max(1, n * pct // 100))})
    for _ in range(repeats):  # before lifecycle_busy, so the targets are still archived
        plan.append({"workload": "archived_followup", "target": rng.choice(archived) if archived else 0})
    for _ in range(repeats):
        plan.append({"workload": "lifecycle_busy", "target": rng.randrange(n), "lifecycle": rng.randrange(10**9)})
    return plan


def apply_lifecycle(seed: int) -> set:
    """Swap 5 active agents with 5 archived ones and mark 3 random agents busy (no history change)."""
    rng = random.Random(seed)
    r = roster.get_agent_roster()
    active, archived = r.get_agents(), [a for a in r.get_agents(include_archived=True) if r.is_archived(a)]
    for name in rng.sample(active, min(5, len(active))):
        r.archive(name)
    for name in rng.sample(archived, min(5, len(archived))):
        r.reactivate(name)
    return set(rng.sample(r.get_agents(include_archived=True), 3))


def run_config(config: str, base: Path, work: Path, plan: List[dict], encoder) -> list:
    folder = work / config
    shutil.copytree(base, folder)
    use_dataset(folder)
    agent_retrieval._dense_ranker = DenseRanker(encoder)
    configure(config)
    records, logged, step = [], [], 0
    agent_retrieval._log_selection = lambda mode, ranked, total: logged.append([(c.name, s) for c, s in ranked])
    for request in plan:
        busy = set()
        if request.get("clear"):
            agent_retrieval._dense_ranker.clear()
            agent_cards.clear_card_cache()
            summarization.forget_agent_working_memories()
        for i in request.get("update", []):
            step += 1
            append_history(i, step)
        if "lifecycle" in request:
            busy = apply_lifecycle(request["lifecycle"])
        run_request(config, query_for(request["target"]), request["target"], busy, request["workload"], records, logged)
    shutil.rmtree(folder)
    return records


def memory_pass(config: str, base: Path, work: Path, encoder) -> dict:
    """Peak during a cold and a warm request, and memory still held after them (tracemalloc)."""
    folder = work / f"{config}-mem"
    shutil.copytree(base, folder)
    use_dataset(folder)
    agent_retrieval._dense_ranker = DenseRanker(encoder)
    configure(config)
    agent_retrieval._log_selection = lambda *args: None
    gc.collect()
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    select_agents(query_for(0))
    cold_peak = tracemalloc.get_traced_memory()[1] - baseline
    tracemalloc.reset_peak()
    before_warm = tracemalloc.get_traced_memory()[0]
    select_agents(query_for(1))
    warm_peak = tracemalloc.get_traced_memory()[1] - before_warm
    gc.collect()
    retained = tracemalloc.get_traced_memory()[0] - baseline
    tracemalloc.stop()
    shutil.rmtree(folder)
    return {"config": config, "cold_peak_mb": cold_peak / 1e6, "warm_peak_mb": warm_peak / 1e6,
            "retained_mb": retained / 1e6, "card_cache_entries": len(agent_cards._history_cache) if config == "B" else 0}


# ---------------------------------------------------------------- summary


def p95(values: List[float]) -> float:
    return float(np.percentile(values, 95)) if values else 0.0


def summarize(records: list) -> Dict[str, dict]:
    out = {}
    for workload in dict.fromkeys(r["workload"] for r in records):
        row = {}
        for config in ("A", "B"):
            rs = [r for r in records if r["config"] == config and r["workload"] == workload]
            cards = sum(r["cards"] for r in rs)
            row[config] = {
                "requests": len(rs),
                "latency_median_ms": statistics.median(r["latency_ms"] for r in rs),
                "latency_p95_ms": p95([r["latency_ms"] for r in rs]),
                "rebuilds_per_request": sum(r["rebuilds"] for r in rs) / len(rs),
                "cache_hit_rate": 1 - sum(r["rebuilds"] for r in rs) / cards if cards else 0.0,
                "log_reads_per_request": sum(r["log_reads"] for r in rs) / len(rs),
                "memory_reads_per_request": sum(r["memory_reads"] for r in rs) / len(rs),
                "embeddings_per_request": sum(r["embeddings"] for r in rs) / len(rs),
                "target_found_rate": sum(r["target_found"] for r in rs) / len(rs),
            }
        a = [r for r in records if r["config"] == "A" and r["workload"] == workload]
        b = [r for r in records if r["config"] == "B" and r["workload"] == workload]
        row["identical_selection"] = all(
            [n for n, _ in x["selected"]] == [n for n, _ in y["selected"]] for x, y in zip(a, b))
        row["identical_cards"] = all(x["cards_fingerprint"] == y["cards_fingerprint"] for x, y in zip(a, b))
        row["max_score_diff"] = max(
            (abs(s1 - s2) for x, y in zip(a, b) for (_, s1), (_, s2) in zip(x["selected"], y["selected"])), default=0.0)
        out[workload] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="50,200,1000,5000")
    parser.add_argument("--entries", default="40,400")
    parser.add_argument("--repeats", type=int, default=10, help="requests per workload (cold: half, at least 3)")
    parser.add_argument("--repeats-5000", type=int, default=5, help="fewer requests for 5,000 agents (slow in A)")
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--baseline", choices=list(BASELINES), default="no-card-cache",
                        help="what configuration A is; B is always the current code")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    settings = get_settings()  # the evaluated solution's retrieval settings (unchanged defaults of config E)
    settings.agent_retrieval, settings.agent_retrieval_threshold, settings.agent_retrieval_top_k = "dense_threshold", 0.25, 5
    agent_retrieval.get_conversation_log = lambda: type("EmptyLog", (), {"iter_entries": lambda self: iter(())})()
    install_counters()
    global BASELINE
    BASELINE = args.baseline
    encoder = make_encoder(args.real_model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.jsonl").unlink(missing_ok=True)
    results = {"encoder": "all-MiniLM-L6-v2" if args.real_model else "hashing-384",
               "baseline": args.baseline, "configs": BASELINES[args.baseline], "runs": []}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for n in [int(x) for x in args.sizes.split(",")]:
            for entries in [int(x) for x in args.entries.split(",")]:
                base = work / f"base-{n}-{entries}"
                build_dataset(base, n, entries)
                disk_mb = sum(p.stat().st_size for p in base.iterdir()) / 1e6
                plan = workload_plan(n, args.repeats_5000 if n >= 5000 else args.repeats)
                records = run_config("A", base, work, plan, encoder) + run_config("B", base, work, plan, encoder)
                memory = [memory_pass(c, base, work, encoder) for c in ("A", "B")]
                shutil.rmtree(base)
                with (out / "requests.jsonl").open("a", encoding="utf-8") as handle:
                    for r in records:
                        handle.write(json.dumps({"agents": n, "entries": entries, **r}) + "\n")
                run = {"agents": n, "entries": entries, "disk_mb": disk_mb, "memory": memory, "workloads": summarize(records)}
                results["runs"].append(run)
                cold, warm = run["workloads"]["cold"], run["workloads"]["warm"]
                print(f"{n:>5} agents x {entries:>3} entries ({disk_mb:7.1f} MB): cold A {cold['A']['latency_median_ms']:8.1f} "
                      f"B {cold['B']['latency_median_ms']:8.1f} ms | warm A {warm['A']['latency_median_ms']:8.1f} "
                      f"B {warm['B']['latency_median_ms']:8.1f} ms", flush=True)
                (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
