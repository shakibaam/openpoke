# Agent lifecycle and threshold retrieval: results

Full tables, setup and reproduction: [DETAILED_RESULTS.md](DETAILED_RESULTS.md).

## 1. Problem and solution

**Problem:** OpenPoke shows the interaction agent every agent ever created, and never retires any.

**Solution** (`AGENT_RETRIEVAL=dense_threshold`, `MAX_ACTIVE_AGENTS=N`):
- **Retrieval:** show at most 5 agent cards with cosine ≥ 0.25 (MiniLM), searched over active *and* archived agents.
- **Lifecycle:** past the limit, the least recently used idle agent is archived. Its files and embedding stay, and sending it a message reactivates it.
- **Performance (added later):** card history caching, a roster name index, and memory offloading for archived agents.

Baseline **A** is the original OpenPoke. Sections 2–4 were measured before the performance work; section 5 measures that work separately.

## 2. Lifecycle simulation (deterministic, no LLM)

![Lifecycle simulation methodology](results/lifecycle/methodology.svg)

![Active agents as more agents are created](results/lifecycle/active_agents.svg)

| After 200 creations | No limit | `MAX_ACTIVE_AGENTS=20` |
|---|---|---|
| Active agents | 200 | **20** (180 archived, 90% fewer) |
| Reactivations of archived agents | – | **30/30** (same name, never re-created) |
| History preserved (log, working memory, description) | – | **200/200** |

## 3. Threshold calibration (MiniLM, no LLM)

36 routing cases at 50 and 200 agents (72 instances); Recall@5 on the 52 that need an existing agent. Chosen threshold: the largest one with the same recall as plain top-5.

| Threshold | Recall@5 | Cases missing a relevant agent | Shown per case | Irrelevant per case | Empty on "new" cases |
|---|---|---|---|---|---|
| none (top-5) | 0.981 | 1 | 5.00 | 4.24 | 0% |
| **0.25 (chosen)** | **0.981** | **1** | **4.58** | **3.82** | **0%** |
| 0.30 | 0.962 | 2 | 4.18 | 3.43 | 0% |
| 0.40 | 0.846 | 8 | 2.47 | 1.81 | 50% |
| 0.50 | 0.615 | 20 | 0.82 | 0.32 | 75% |

## 4. End-to-end evaluation (real LLM)

15 new scenarios over a 50-agent world (4 reuse active, 4 need an archived/dormant agent, 4 need a new agent, 3 look-alikes), run with A and with E (proposed, `MAX_ACTIVE_AGENTS=20`). Execution mocked. The intermediate configuration D is in [DETAILED_RESULTS.md](DETAILED_RESULTS.md#3-end-to-end-evaluation-evaluatepy-e2e_scenariospy).

![End-to-end evaluation methodology](results/e2e-20261209-183547/methodology_baseline_vs_proposed.svg)

| Metric | A baseline | E proposed |
|---|---|---|
| **Routing accuracy** | 93.3% (14/15) | **100%** (15/15) |
| **Correct reuse of older agents (4 scenarios)** | 75% | **100%** |
| **Agents shown** per request | 50 | **3.9** |
| **Size of agent information shown to the Interaction Agent** (characters) | 2,079 | **1,144** |
| **Active agents** (mean / max) | 50.3 / 51 | **20 / 20** |

A's only error: a Lufthansa refund routed to "Lufthansa Miles and More" (names only, no history to tell them apart). E found and reactivated all 4 archived agents.

## 5. Performance optimizations (synthetic, no LLM)

Each optimization was benchmarked against the code just before it, on byte-identical data and requests (three separate runs).

| Optimization | Before | After | Main result |
|---|---|---|---|
| 1. **History caching** | every request rebuilds every card from its files | card history cached until the agent's files change | warm request at 1,000 × 400: **901 → 54 ms** |
| 2. **Roster indexing** | roster lookups scan the whole roster (O(N²) per request) | name index (O(1) lookups) | warm request at 5,000 × 400: **983 → 132 ms** |
| 3. **Memory offloading** | archiving changes the status only | archiving releases cached history and working-memory objects | memory at 5,000 × 400: **39.7 → 24.4 MB** |

All three returned identical retrieval results on every request (same agents, order, cards and scores).

### Memory offloading

![Memory offloading evaluation methodology](results/offloading/memory_offloading.svg)

Synthetic agents ([benchmark_dataset.json](benchmark_dataset.json)): archive all but 20, send 11 requests (half aimed at archived agents), then reactivate 5. Hashing encoder; memory via `tracemalloc`.

| Agents × log entries | Retained memory, before → after | Saved per archived agent | Retrieval latency, before → after |
|---|---|---|---|
| 1,000 × 40 | 6.49 → 4.52 MB | 2.0 KB | 22.2 → 11.8 ms |
| 1,000 × 400 | 7.50 → 4.51 MB | 3.1 KB | 25.6 → 11.4 ms |
| 5,000 × 40 | 34.49 → 24.38 MB | 2.0 KB | 151 → 75 ms* |
| 5,000 × 400 | 39.74 → 24.41 MB | 3.1 KB | 146 → 72 ms |

\* Clean rerun; the main run was under load (115 → 129 ms). Both are saved: [summary.json](results/offloading/summary.json), [rerun_5000x40.json](results/offloading/rerun_5000x40.json).

Same retrieval results, and reactivated agents had the same history as before archiving.

## 6. Limitations

- **Small end-to-end dataset:** 15 scenarios; A and E differ by one. Execution was mocked, so task success is not measured.
- **Tokens and cost went up:** 40,420 vs 28,703 input tokens per scenario ($1.30 vs $0.93 for 15), from extra tool iterations, not retrieval.
- **Offloading saves little:** each agent keeps its ~3 KB embedding to stay searchable, so about 15 MB at 5,000 agents. Selected archived agents (≤ 5) are read from disk, and after a restart the first request reads every agent.
- **Synthetic benchmarks:** hashing encoder and synthetic agents; they show unchanged results and speed/memory, not routing quality.

More in [DETAILED_RESULTS.md](DETAILED_RESULTS.md#5-additional-limitations).
