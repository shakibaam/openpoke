"""Benchmarks for the lifecycle's performance work (offline: no LLM calls).

Three experiments, one per optimization. Each sets the code state it measures, so it can be rerun on the current
code; configurations A and B differ only in that one optimization:

    history-caching   A: no card history cache    B: card history cache  (both: linear roster lookups, no offloading)
    roster-index      A: linear roster lookups    B: roster name index   (both: card cache, no offloading)
    offloading        A: no memory offloading     B: memory offloading   (both: card cache, roster index)

Data: synthetic agents generated from benchmark_dataset.json (agents, history templates, queries, workloads) in a
temporary folder; server/data is never touched. Retrieval is the real select_agents() in dense_threshold mode
(0.25, top 5) with a deterministic hashing encoder, or MiniLM with --real-model. A and B get byte-identical data
and the same request sequence.

Usage (from the repository root):
    python -m server.evals.lifecycle.benchmark history-caching --out server/evals/lifecycle/results/history_caching
    python -m server.evals.lifecycle.benchmark history-caching --real-model --sizes 200,1000 --repeats 6 \\
        --out server/evals/lifecycle/results/history_caching_minilm      # needs requirements-retrieval.txt
    python -m server.evals.lifecycle.benchmark roster-index --out server/evals/lifecycle/results/roster_index
    python -m server.evals.lifecycle.benchmark offloading --out server/evals/lifecycle/results/offloading
    python -m server.evals.lifecycle.benchmark report server/evals/lifecycle/results/history_caching  # tables.md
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
from pathlib import Path
from typing import Dict, List

import numpy as np

from ...config import get_settings
from ...services.conversation.summarization import SummaryState
from ...services.conversation.summarization.working_memory_log import WorkingMemoryLog
from ...services.execution import agent_cards, agent_retrieval, lifecycle, log_store, roster, summarization
from ...services.execution.agent_retrieval import DenseRanker, select_agents

DATA = json.loads(Path(__file__).with_name("benchmark_dataset.json").read_text(encoding="utf-8"))
TOPICS = DATA["agents"]["topics"]
ACTIVE = DATA["agents"]["active_agents"]
TIMESTAMP = DATA["history"]["timestamp"]
CYCLE = DATA["history"]["cycle"]
MEMORY = DATA["working_memory"]
UPDATE = DATA["history_update"]
BENCH = DATA["benchmarks"]


# ---------------------------------------------------------------- dataset (rules in benchmark_dataset.json)


def topic(i: int) -> str:
    return TOPICS[i % len(TOPICS)]


def agent_name(i: int) -> str:
    return DATA["agents"]["name"].format(i=i, topic=topic(i))


def entry_text(rule: dict, i: int, j: int, extra: str = "", step: int = 0) -> str:
    text = rule.get("prefix", "") + rule["template"].format(i=i, j=j, topic=topic(i), extra=extra, step=step) * rule.get("times", 1)
    return text[: rule["max_chars"]] if "max_chars" in rule else text


def entry_lines(i: int, entries: int) -> List[tuple]:
    return [(CYCLE[j % len(CYCLE)]["tag"], entry_text(CYCLE[j % len(CYCLE)], i, j)) for j in range(entries)]


def summary_text(i: int) -> str:
    return (MEMORY["summary_template"].format(i=i, topic=topic(i)) * MEMORY["summary_times"])[: MEMORY["summary_max_chars"]]


def query_for(i: int) -> str:
    return DATA["query"]["template"].format(i=i, topic=topic(i))


def check_example() -> None:
    """The example in benchmark_dataset.json is what the rules generate."""
    example = DATA["example"]
    i = int(example["name"].split()[1])
    assert example["name"] == agent_name(i)
    assert example["first_entries"] == [{"tag": t, "text": p} for t, p in entry_lines(i, len(example["first_entries"]))]
    assert example["query"] == query_for(i)


def line(tag: str, payload: str) -> str:
    return f'<{tag} timestamp="{TIMESTAMP}">{log_store._encode_payload(payload)}</{tag}>\n'


def build_dataset(folder: Path, n: int, entries: int) -> None:
    """n agents (the newest ACTIVE active, the rest archived); a .log and a .memory file per agent, as the app writes them."""
    folder.mkdir(parents=True)
    agents = []
    for i in range(n):
        name = agent_name(i)
        slug = log_store._slugify(name)
        rows = entry_lines(i, entries)
        (folder / f"{slug}.log").write_text("".join(line(t, p) for t, p in rows), encoding="utf-8")
        summarized = entries >= MEMORY["summarized_from_entries"]
        state = SummaryState(summary_text=summary_text(i) if summarized else "",
                             last_index=entries - 9 if summarized else -1, updated_at=None, unsummarized_entries=[])
        WorkingMemoryLog(folder / f"{slug}.memory").write_summary_state(state)
        with (folder / f"{slug}.memory").open("a", encoding="utf-8") as handle:
            for t, p in rows[-MEMORY["unsummarized_tail"]:] if summarized else rows:
                handle.write(line(t, p))
        status = "active" if i >= n - ACTIVE else "archived"
        agents.append({"name": name, "description": DATA["agents"]["roster_description"], "status": status})
    (folder / "roster.json").write_text(json.dumps(agents), encoding="utf-8")


def make_all_active(folder: Path) -> None:
    """Offloading starts with every agent active (saved through AgentRoster, as the app would)."""
    r = roster.AgentRoster(folder / "roster.json")
    for agent in r._agents:
        agent["status"] = roster.ACTIVE
    r.save()


def use_dataset(folder: Path) -> None:
    """Point the app's singletons at the folder and drop every in-process cache."""
    log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(folder)
    roster._agent_roster = roster.AgentRoster(folder / "roster.json")
    summarization.forget_agent_working_memories()
    agent_cards.clear_card_cache()
    agent_retrieval._archived_records.clear()


def append_history(i: int, step: int) -> None:
    """A history update for agent i: a request and a response, in the .log and the .memory mirror."""
    name = agent_name(i)
    path = log_store.get_execution_agent_logs()._log_path(name)
    memory = summarization.get_agent_working_memory(name)
    request = entry_text(CYCLE[0], i, j=10_000 + step, extra=UPDATE["request"]["extra"].format(step=step))
    for tag, payload in [("agent_request", request), ("agent_response", UPDATE["response"].format(step=step, i=i))]:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line(tag, payload))
        memory.append_entry(tag, payload, TIMESTAMP)


# ---------------------------------------------------------------- code state per configuration

EXPERIMENTS = {
    "history-caching": ({"card_cache": False, "roster_index": False, "offloading": False},
                        {"card_cache": True, "roster_index": False, "offloading": False}),
    "roster-index": ({"card_cache": True, "roster_index": False, "offloading": False},
                     {"card_cache": True, "roster_index": True, "offloading": False}),
    "offloading": ({"card_cache": True, "roster_index": True, "offloading": False},
                   {"card_cache": True, "roster_index": True, "offloading": True}),
}
DESCRIPTIONS = {
    "history-caching": "A = embedding cache only, B = + card cache",
    "roster-index": "A = card cache + linear roster lookups (before the roster index), B = card cache + roster index",
    "offloading": "A = card cache + roster index, archiving changes the status only; B = + memory offloading",
}
STATE = dict(EXPERIMENTS["offloading"][1])
_OFFLOADING_SELECT = agent_retrieval._select_above_threshold
_INDEXED = (roster.AgentRoster.get_status, roster.AgentRoster.get_description)


def _select_without_offloading(latest_text, busy_names, k, threshold):
    """dense_threshold before offloading: every agent's card is built (cached or not) and scored."""
    names = roster.get_agent_roster().get_agents(include_archived=True)
    cards = agent_cards.build_cards(names, busy_names, cached=STATE["card_cache"])
    ranked = agent_retrieval._dense_ranker.rank_with_scores(agent_retrieval.build_query(latest_text), cards, k, threshold)
    agent_retrieval._log_selection(f"dense_threshold {threshold:.2f}", ranked, len(names))
    return [card for card, _ in ranked], len(names)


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


def set_state(state: dict) -> None:
    STATE.update(state)
    agent_retrieval._select_above_threshold = _OFFLOADING_SELECT if state["offloading"] else _select_without_offloading
    roster.AgentRoster.get_status, roster.AgentRoster.get_description = (
        _INDEXED if state["roster_index"] else (_linear_get_status, _linear_get_description))


# ---------------------------------------------------------------- instrumentation


class Counters:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.cards = self.rebuilds = self.log_reads = self.memory_reads = self.embeddings = 0


COUNT = Counters()


def install_counters() -> None:
    """Count cards built, history reads (rebuilds), full .log and .memory reads, and embedded documents."""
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


def start(folder: Path, state: dict, encoder) -> list:
    """Use the folder's data with this configuration's code state; returns the list the selections are logged to."""
    use_dataset(folder)
    set_state(state)
    agent_retrieval._dense_ranker = DenseRanker(encoder)
    logged: list = []
    agent_retrieval._log_selection = lambda mode, ranked, total: logged.append([(c.name, s) for c, s in ranked])
    return logged


# ---------------------------------------------------------------- history-caching and roster-index workloads


def workload_plan(n: int, repeats: int, seed: int) -> List[dict]:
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
    """Swap active and archived agents and mark some busy (no history change)."""
    rules = BENCH["history_caching_and_roster_index"]["workloads"]["lifecycle_busy"]
    rng = random.Random(seed)
    r = roster.get_agent_roster()
    active, archived = r.get_agents(), [a for a in r.get_agents(include_archived=True) if r.is_archived(a)]
    for name in rng.sample(active, min(rules["archive_active"], len(active))):
        r.archive(name)
    for name in rng.sample(archived, min(rules["reactivate_archived"], len(archived))):
        r.reactivate(name)
    return set(rng.sample(r.get_agents(include_archived=True), rules["mark_busy"]))


def run_request(config: str, query: str, target: int, busy: set, workload: str, records: list, logged: list) -> None:
    COUNT.reset()
    logged.clear()
    began = time.perf_counter()
    selected, total = select_agents(query, busy)
    latency = time.perf_counter() - began
    records.append({
        "config": config, "workload": workload, "latency_ms": latency * 1000,
        "cards": COUNT.cards, "rebuilds": COUNT.rebuilds, "log_reads": COUNT.log_reads,
        "memory_reads": COUNT.memory_reads,
        "embeddings": max(COUNT.embeddings - 1, 0),  # minus the query embedding
        "selected": [[name, score] for name, score in logged[0]] if logged else [],
        "cards_fingerprint": hashlib.sha1(repr(selected).encode()).hexdigest(), "target": agent_name(target),
        "target_found": agent_name(target) in [c.name for c in selected], "total": total,
    })


def run_workloads(config: str, state: dict, base: Path, work: Path, plan: List[dict], encoder) -> list:
    folder = work / config
    shutil.copytree(base, folder)
    logged = start(folder, state, encoder)
    records, step = [], 0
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


def workload_memory(config: str, state: dict, base: Path, work: Path, encoder) -> dict:
    """Peak during a cold and a warm request, and memory still held after them (tracemalloc)."""
    folder = work / f"{config}-mem"
    shutil.copytree(base, folder)
    start(folder, state, encoder)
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


def main_workloads(args, experiment: str, encoder, work: Path, out: Path) -> None:
    rules = BENCH["history_caching_and_roster_index"]
    (out / "requests.jsonl").unlink(missing_ok=True)
    results = {"encoder": "all-MiniLM-L6-v2" if args.real_model else "hashing-384", "experiment": experiment,
               "configs": DESCRIPTIONS[experiment], "runs": []}
    for n in args.sizes:
        for entries in args.entries:
            base = work / f"base-{n}-{entries}"
            build_dataset(base, n, entries)
            disk_mb = sum(p.stat().st_size for p in base.iterdir()) / 1e6
            repeats = args.repeats or (rules["requests_per_workload_at_5000_agents"] if n >= 5000 else rules["requests_per_workload"])
            plan = workload_plan(n, repeats, rules["seed"])
            states = dict(zip("AB", EXPERIMENTS[experiment]))
            records = [r for c in "AB" for r in run_workloads(c, states[c], base, work, plan, encoder)]
            memory = [workload_memory(c, states[c], base, work, encoder) for c in "AB"]
            shutil.rmtree(base)
            with (out / "requests.jsonl").open("a", encoding="utf-8") as handle:
                for r in records:
                    handle.write(json.dumps({"agents": n, "entries": entries, **r}) + "\n")
            run = {"agents": n, "entries": entries, "disk_mb": disk_mb, "memory": memory, "workloads": summarize(records)}
            results["runs"].append(run)
            warm = run["workloads"]["warm"]
            print(f"{n:>5} agents x {entries:>3} entries: warm A {warm['A']['latency_median_ms']:8.1f} "
                  f"B {warm['B']['latency_median_ms']:8.1f} ms", flush=True)
            (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "tables.md").write_text(render_tables(results), encoding="utf-8")


# ---------------------------------------------------------------- offloading protocol


def offloading_plan(n: int, seed: int) -> dict:
    rng = random.Random(seed)
    archived = list(range(n - ACTIVE))
    reactivate = rng.sample(archived, 5)
    targets = rng.sample(archived, 5) + [rng.randrange(n) for _ in range(5)]
    rng.shuffle(targets)
    return {"after_archive": targets, "reactivate": reactivate}


def archive_all_but_recent(n: int, offload: bool) -> list:
    """Roster status for all but the newest ACTIVE agents (saved once), plus offload_agent with offloading.
    This is what lifecycle.archive_agent does after its safety checks."""
    r = roster.get_agent_roster()
    archived = [agent_name(i) for i in range(n - ACTIVE)]
    for name in archived:
        r._index[name]["status"] = roster.ARCHIVED
    r.save()
    if offload:
        for name in archived:
            lifecycle.offload_agent(name)
    return archived


def offloading_request(target: int, out: list, logged: list) -> None:
    logged.clear()
    COUNT.reset()
    began = time.perf_counter()
    selected, _ = select_agents(query_for(target))
    out.append({"target": agent_name(target), "latency_ms": (time.perf_counter() - began) * 1000,
                "reads": COUNT.rebuilds, "selected": [[name, s] for name, s in logged[0]],
                "cards": [repr(c) for c in selected], "found": agent_name(target) in [c.name for c in selected]})


def offloading_run(config: str, state: dict, base: Path, work: Path, n: int, measure_memory: bool, encoder) -> dict:
    folder = work / f"{config}-{'mem' if measure_memory else 'time'}"
    shutil.copytree(base, folder)
    logged = start(folder, state, encoder)
    p = offloading_plan(n, BENCH["offloading"]["seed"])
    memory = {}
    if measure_memory:
        gc.collect()
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]

    def snapshot(label):
        if measure_memory:
            gc.collect()
            memory[label] = (tracemalloc.get_traced_memory()[0] - baseline) / 1e6

    def objects():
        return {"history_cache": len(agent_cards._history_cache), "working_memories": len(summarization._memories),
                "embeddings": len(agent_retrieval._dense_ranker._cache), "archived_records": len(agent_retrieval._archived_records)}

    warmup, first, steady, reactivated = [], [], [], []
    for target in (n - 1, n - 2):
        offloading_request(target, warmup, logged)
    snapshot("all_active_warm")
    counts = {"all_active_warm": objects()}
    pre_archive = {c.name: c for c in agent_cards.build_cards([agent_name(i) for i in p["reactivate"]])}

    archive_all_but_recent(n, offload=state["offloading"])
    snapshot("after_archiving")
    counts["after_archiving"] = objects()
    offloading_request(p["after_archive"][0], first, logged)
    for target in p["after_archive"]:
        offloading_request(target, steady, logged)
    snapshot("after_retrieval")
    counts["after_retrieval"] = objects()

    r = roster.get_agent_roster()
    for i in p["reactivate"]:
        r.reactivate(agent_name(i))
    for i in p["reactivate"]:
        offloading_request(i, reactivated, logged)
    snapshot("after_reactivation")
    counts["after_reactivation"] = objects()
    restored = {c.name: c for c in agent_cards.build_cards([agent_name(i) for i in p["reactivate"]])}
    history_preserved = all(
        (restored[k].recent_tasks, restored[k].summary, restored[k].last_used, restored[k].description)
        == (v.recent_tasks, v.summary, v.last_used, v.description) for k, v in pre_archive.items())
    if measure_memory:
        tracemalloc.stop()
    shutil.rmtree(folder)
    return {"memory_mb": memory, "objects": counts, "warmup": warmup, "first": first, "steady": steady,
            "reactivated": reactivated, "history_preserved": history_preserved}


def latency(rows):
    values = [r["latency_ms"] for r in rows]
    return {"median_ms": statistics.median(values), "p95_ms": float(np.percentile(values, 95)),
            "reads_per_request": sum(r["reads"] for r in rows) / len(rows)}


def main_offloading(args, encoder, work: Path, out: Path) -> None:
    rules = BENCH["offloading"]
    states = dict(zip(("before", "after"), EXPERIMENTS["offloading"]))
    # Throwaway run: the first run in a process allocates ~2.6 MB once (lazy imports and interpreter caches),
    # which would otherwise be counted as memory retained by the first configuration.
    warm = work / "warmup"
    build_dataset(warm, rules["throwaway_warmup_dataset"]["agents"], rules["throwaway_warmup_dataset"]["entries"])
    for config in ("before", "after"):
        offloading_run(config, states[config], warm, work, rules["throwaway_warmup_dataset"]["agents"], True, encoder)
    shutil.rmtree(warm)
    results = []
    for n in args.sizes:
        for entries in args.entries:
            base = work / f"base-{n}-{entries}"
            build_dataset(base, n, entries)
            make_all_active(base)
            row = {"agents": n, "entries": entries}
            for config in ("before", "after"):
                timed = offloading_run(config, states[config], base, work, n, False, encoder)
                mems = [offloading_run(config, states[config], base, work, n, True, encoder) for _ in range(rules["memory_passes"])]
                row[config] = {
                    # median of 3 passes: a sporadic one-off ~2.6 MB allocation otherwise lands in a random checkpoint
                    "memory_mb": {k: statistics.median(m["memory_mb"][k] for m in mems) for k in mems[0]["memory_mb"]},
                    "memory_mb_passes": [m["memory_mb"] for m in mems], "objects": mems[0]["objects"],
                    "first_after_archive": latency(timed["first"]), "steady": latency(timed["steady"]),
                    "reactivated": latency(timed["reactivated"]), "history_preserved": timed["history_preserved"],
                    "requests": timed["steady"] + timed["reactivated"],
                }
            b, a = row["before"], row["after"]
            pairs = list(zip(b["requests"], a["requests"]))
            row["identical_selection"] = all([x[0] for x in rb["selected"]] == [x[0] for x in ra["selected"]] for rb, ra in pairs)
            row["identical_cards"] = all(rb["cards"] == ra["cards"] for rb, ra in pairs)
            row["max_score_diff"] = max((abs(x[1] - y[1]) for rb, ra in pairs
                                         for x, y in zip(rb["selected"], ra["selected"])), default=0.0)
            row["targets_found"] = [sum(r["found"] for r in b["requests"]), sum(r["found"] for r in a["requests"]), len(pairs)]
            for config in ("before", "after"):
                del row[config]["requests"]
            shutil.rmtree(base)
            results.append(row)
            print(f"{n:>5} x {entries:>3}: retained after retrieval {b['memory_mb']['after_retrieval']:.2f} -> "
                  f"{a['memory_mb']['after_retrieval']:.2f} MB | steady {b['steady']['median_ms']:.1f} -> "
                  f"{a['steady']['median_ms']:.1f} ms | identical {row['identical_selection'] and row['identical_cards']}",
                  flush=True)
            (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- tables for workload results

WORKLOADS = ["cold", "warm", "update_1pct", "update_5pct", "update_10pct", "archived_followup", "lifecycle_busy"]


def _fmt(ms: float) -> str:
    return f"{ms:,.1f}" if ms < 100 else f"{ms:,.0f}"


def render_tables(summary: dict) -> str:
    runs = summary["runs"]
    out = [f"Encoder: {summary['encoder']}", ""]
    configs = summary.get("configs", DESCRIPTIONS["history-caching"])  # older summaries lack it
    out += [f"## Retrieval latency, median ms (P95 in brackets): {configs}", ""]
    out.append("| Agents × entries | Logs on disk | Workload | A | B | Speed-up |")
    out.append("|---|---|---|---|---|---|")
    for run in runs:
        for w in WORKLOADS:
            if w not in run["workloads"]:
                continue
            a, b = run["workloads"][w]["A"], run["workloads"][w]["B"]
            out.append(f"| {run['agents']:,} × {run['entries']} | {run['disk_mb']:,.0f} MB | {w} | "
                       f"{_fmt(a['latency_median_ms'])} ({_fmt(a['latency_p95_ms'])}) | "
                       f"{_fmt(b['latency_median_ms'])} ({_fmt(b['latency_p95_ms'])}) | "
                       f"{a['latency_median_ms'] / b['latency_median_ms']:.1f}× |")

    out += ["", "## Work per request in B (the last column is A)", ""]
    out.append("| Agents × entries | Workload | Cards built | Rebuilt | Hit rate | Log reads | Memory reads | Embeddings | A: log reads |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        for w in WORKLOADS:
            if w not in run["workloads"]:
                continue
            a, b = run["workloads"][w]["A"], run["workloads"][w]["B"]
            out.append(f"| {run['agents']:,} × {run['entries']} | {w} | {run['agents']:,} | {b['rebuilds_per_request']:,.0f} | "
                       f"{b['cache_hit_rate']:.1%} | {b['log_reads_per_request']:,.0f} | {b['memory_reads_per_request']:,.0f} | "
                       f"{b['embeddings_per_request']:,.0f} | {a['log_reads_per_request']:,.0f} |")

    out += ["", "## Memory (tracemalloc, MB)", ""]
    out.append("| Agents × entries | Cold peak A | Cold peak B | Warm peak A | Warm peak B | Retained A | Retained B | Extra retained by B | Per agent |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        a, b = run["memory"]
        extra = b["retained_mb"] - a["retained_mb"]
        out.append(f"| {run['agents']:,} × {run['entries']} | {a['cold_peak_mb']:.2f} | {b['cold_peak_mb']:.2f} | "
                   f"{a['warm_peak_mb']:.2f} | {b['warm_peak_mb']:.2f} | {a['retained_mb']:.2f} | {b['retained_mb']:.2f} | "
                   f"{extra:.2f} | {extra * 1e6 / run['agents'] / 1e3:.2f} KB |")

    out += ["", "## Correctness: A vs B on identical requests", ""]
    out.append("| Agents × entries | Requests | Same selected agents | Same cards | Max score difference | Target found A / B |")
    out.append("|---|---|---|---|---|---|")
    for run in runs:
        ws = run["workloads"].values()
        requests = sum(w["A"]["requests"] for w in ws)
        found_a = sum(w["A"]["target_found_rate"] * w["A"]["requests"] for w in ws)
        found_b = sum(w["B"]["target_found_rate"] * w["B"]["requests"] for w in ws)
        out.append(f"| {run['agents']:,} × {run['entries']} | {requests} | {all(w['identical_selection'] for w in ws)} | "
                   f"{all(w['identical_cards'] for w in ws)} | {max(w['max_score_diff'] for w in ws):.1e} | "
                   f"{found_a:.0f} / {found_b:.0f} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "report"])
    parser.add_argument("folder", nargs="?", type=Path, help="report: a results folder with summary.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sizes", help="agent counts, e.g. 200,1000 (default: benchmark_dataset.json)")
    parser.add_argument("--entries", default=",".join(map(str, DATA["history"]["entries_per_agent"])))
    parser.add_argument("--repeats", type=int, help="requests per workload (default: benchmark_dataset.json)")
    parser.add_argument("--real-model", action="store_true", help="all-MiniLM-L6-v2 instead of the hashing encoder")
    args = parser.parse_args()
    if args.experiment == "report":
        if not args.folder:
            parser.error("report needs a results folder")
        text = render_tables(json.loads((args.folder / "summary.json").read_text()))
        (args.folder / "tables.md").write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.out:
        parser.error("--out is required")
    check_example()
    key = "offloading" if args.experiment == "offloading" else "history_caching_and_roster_index"
    args.sizes = [int(x) for x in (args.sizes.split(",") if args.sizes else BENCH[key]["agents"])]
    args.entries = [int(x) for x in str(args.entries).split(",")]

    settings = get_settings()
    settings.agent_retrieval = DATA["retrieval"]["mode"]
    settings.agent_retrieval_threshold, settings.agent_retrieval_top_k = DATA["retrieval"]["threshold"], DATA["retrieval"]["top_k"]
    agent_retrieval.get_conversation_log = lambda: type("EmptyLog", (), {"iter_entries": lambda self: iter(())})()
    install_counters()
    encoder = make_encoder(args.real_model)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if args.experiment == "offloading":
            main_offloading(args, encoder, Path(tmp), args.out)
        else:
            main_workloads(args, args.experiment, encoder, Path(tmp), args.out)


if __name__ == "__main__":
    main()
