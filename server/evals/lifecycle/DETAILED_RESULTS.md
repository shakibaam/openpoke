# Detailed results: agent lifecycle, threshold retrieval and performance

The full metrics and details behind [RESULTS.md](RESULTS.md). All numbers come from the saved runs; nothing here was rerun.

## 1. Lifecycle simulation (`simulate.py`, deterministic, no LLM)

**Workload** (the same for both configurations, seeded, from an empty folder):
- **Creation:** the routing dataset's 200 agents are created one per simulated minute, with their real names, descriptions and first task. Each also gets a working-memory summary.
- **Reuse:** after every 5th creation, one earlier agent, chosen at random with seed 7, gets a follow-up task. That makes 40 follow-ups and 240 operations.
- **What's real:** every operation goes through the real `send_message_to_agent`: roster, capacity check, least-recently-used archiving and reactivation.
- **What's faked:** only execution, which writes a response to the log like a finished task.

Other limits would behave the same way: active = min(created, limit).

| Agents created | 25 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| Active, unlimited | 25 | 50 | 100 | 150 | **200** |
| Active, `MAX_ACTIVE_AGENTS=20` | 20 | 20 | 20 | 20 | **20** |

| | Unlimited | `MAX_ACTIVE_AGENTS=20` |
|---|---|---|
| Final active / archived | 200 / 0 | **20 / 180** |
| Follow-ups to archived agents, reactivated (not re-created) | – | **30/30** |
| History kept on reactivation (log, working memory, description) | – | **30/30** |
| History kept, all agents at the end | 200/200 | **200/200** |

- 30 of the 40 follow-ups went to archived agents. All 30 were reactivated under the same name, with their log, working memory and description unchanged while archived, and the new task appended to the same log.
- **Negative control:** with a deliberately broken archive step that deletes working memory, all 30 reactivations still happen, but history is kept for only 3/30 reactivated agents and 43/200 agents overall, so the history check really catches failures.

**Out of scope here:** the safety rules, covered by the functional tests instead:
- busy and trigger protection, and the target agent itself (`test_agent_capacity.py`, `test_agent_lifecycle.py`);
- the soft cap when nothing can be archived (`test_soft_cap_when_no_agent_can_be_archived`);
- concurrent executions (`test_busy_tracking.py`).

## 2. Threshold calibration (`calibrate.py`)

**Data:** the routing dataset's 36 cases at the 50- and 200-agent roster sizes, 72 instances in total:
- 52 instances need an existing agent and are scored with Recall@5;
- 8 instances are "new" cases where no agent fits;
- 12 instances only allow a clarifying question or only new agents.

**Selection rule, fixed in advance:** the largest threshold that loses no relevant agent compared with plain top-5. 0.25 is that threshold; higher ones start dropping relevant agents because relevant and irrelevant scores overlap.

**Score distributions (the scores overlap):**
- The relevant agent's best score: minimum 0.25, 10th percentile 0.36, median 0.54.
- The best irrelevant score on "new" cases: median 0.41, maximum 0.55.
- A threshold that filters much also drops relevant agents. 0.25 keeps recall but removes only about 8% of candidates; top-k does most of the context reduction.

Per-case scores: `results/calibration/case_scores.jsonl`; summary: `results/calibration/threshold_calibration.json`.

## 3. End-to-end evaluation (`evaluate.py`, `e2e_scenarios.py`)

**Configurations:** [RESULTS.md](RESULTS.md) compares only A and E; all three were run on the same 15 scenarios (45 runs) and are reported here.
- **A baseline:** original OpenPoke: all 50 agents shown by name, original delegation prompt, no capacity limit.
- **D dense top-5 (intermediate):** top-5 MiniLM AgentCards over all 50 active agents, improved prompt, no capacity limit.
- **E proposed:** MiniLM cosine ≥ 0.25 (top 5) over active and archived agents, improved lifecycle-aware prompt, `MAX_ACTIVE_AGENTS=20`.

**Setup details:**
- **Scenarios:** 15 new requests (not calibration cases) over the routing dataset's 50-agent world: 4 reuse an active agent; 4 need an agent that is archived in E (dormant in A and D); 4 need a new agent; 3 must choose among close look-alikes with the same person, company or topic.
- **Mocked execution:** tripwires blocked and counted any execution-agent or Gmail access; there were **0 attempts**.
- **Same conditions:** `anthropic/claude-sonnet-5.5` for every configuration, conversation summarization off.
- **E:** `MAX_ACTIVE_AGENTS=20`; the 30 least recently used agents were archived at the start through the real safety checks.

**Dry run** (fake LLM that picks the first listed agent; checks plumbing only, `results/e2e-dry-run/`): all parts connect, and in E the correct agent was ranked first in all 11 scenarios that need an existing agent.

**Real LLM run** (`results/e2e-20261209-183547/`, 45 scenarios, $3.66, 0 API errors):

| Metric | A baseline | D dense top-5 | E proposed |
|---|---|---|---|
| **Routing accuracy** | 93.3% (14/15) | 100% | **100%** |
| **Redundant agent creation** (11 scenarios needing an existing agent) | 0% | 0% | **0%** |
| **Correct reuse** of an active agent (7) | 100% | 100% | **100%** |
| **Correct routing to the archived (E) or dormant (A, D) agent** (4) | 75% | 100% | **100%** |
| **Reactivation success** (archived agent used *and* reactivated) | – | – | **4/4** |
| Correct new agent (4) | 100% | 100% | 100% |
| **Agents shown** per request | 50 | 5.0 | **3.9** |
| **`<active_agents>` size** (characters) | 2,079 | 1,383 | **1,144** |
| **Active agents** after each scenario (mean / max) | 50.3 / 51 | 50.3 / 51 | **20 / 20** |

**By scenario type** (accuracy):

| Type | A | D | E |
|---|---|---|---|
| reuse active (4) | 100% | 100% | 100% |
| archived or dormant (4) | 75% | 100% | 100% |
| new (4) | 100% | 100% | 100% |
| similar but distinct (3) | 100% | 100% | 100% |

**Token, latency and cost metrics:**

| | A | D | E |
|---|---|---|---|
| First-call input tokens | 5,345 | 5,280 | 5,378 |
| Input tokens per scenario | 28,703 | 44,098 | 40,420 |
| LLM calls per scenario | 4.8 | 7.2 | 6.5 |
| LLM latency per scenario | 5.6 s | 7.4 s | 6.9 s |
| Cost (15 scenarios) | $0.93 | $1.42 | $1.30 |

**Detailed findings:**
1. **Context:** at 50 agents the first-call prompt is about the same size in all configurations, because the system prompt dominates and E's prompt has three extra rules. The advantage grows with roster size, since E shows at most 5 agents however many exist.
2. **Tokens:** D and E use more tokens per scenario than A, because they often reach the interaction agent's limit of 8 LLM calls even though every scenario made exactly 1 delegation. It comes from the improved prompt or the tool loop, not from retrieval or the lifecycle.
3. **Older agents:** in A and D the 4 older agents remain active (just not recently used); in E they start archived and must be found by retrieval and reactivated.
4. **A's only error** was a near-duplicate: a Lufthansa refund routed to "Lufthansa Miles and More". With names only, there is no history to tell them apart.

## 4. Performance optimizations (`benchmark.py`, synthetic, no LLM)

Three optimizations were added after the evaluations above, one at a time. They were **not** included when sections 1–3 were measured. Each has its own benchmark run, comparing a baseline (A) with the same code plus that one optimization (B). These are **three separate runs**, made at different times on the same machine, not one controlled experiment.

| # | Optimization | A (baseline) | B (improved) | Measured at |
|---|---|---|---|---|
| 1 | **History caching** | every request rebuilds every agent's card from its `.log` and `.memory` files | a card's history part is cached and rebuilt only when its file signature (mtime, size, inode) changes | commit `9fca6b4` (roster lookups still linear, no offloading) |
| 2 | **Roster indexing** | `get_status` / `get_description` scan the roster: O(N) per card, O(N²) per request | name → entry dictionary: O(1) lookups | commit `c9bbd9e` (card cache on, no offloading) |
| 3 | **Memory offloading** | archiving changes the roster status only; archived agents get a cached card every request | archiving releases cached history and working-memory objects; archived agents are scored from their kept embeddings | the change after `530f43a` (card cache and index on) |

**Shared setup** (generated by [benchmark_data.py](benchmark_data.py); sizes and seeds in [benchmark_dataset.json](benchmark_dataset.json)):
- **Agents:** synthetic, generated from the agent number: name, 4-entry history cycle (request, action, 500-character tool response, response), a 1,000-character summary when an agent has at least 48 entries, and a follow-up query per agent. 20 agents are active and the rest archived.
- **Data:** written to a temporary folder in the app's real file formats; A and B get byte-identical copies.
- **Retrieval:** the real `select_agents()` in `dense_threshold` mode (0.25, top 5). The encoder is a deterministic hashing encoder (384 dimensions), except one MiniLM validation of optimization 1.
- **Requests:** the same seeded sequence in A and B.
- **Correctness:** checked on every request: selected agents and order, the full `AgentCard`s, and scores.
- **Memory:** `tracemalloc` in a separate pass, so it does not slow the timed requests.

**Workloads** for optimizations 1 and 2 (10 requests each, 5 with 5,000 agents):

| Workload | Before each request |
|---|---|
| cold | in-process caches cleared |
| warm | nothing changes |
| 1% / 5% / 10% updated | that share of agents gets a new request and response |
| archived follow-up | nothing changes; the target is archived |
| lifecycle + busy | 5 agents archived, 5 reactivated, 3 marked busy; no history change |

**Protocol** for optimization 3 (all agents start active):
1. Warm up.
2. Archive all but 20.
3. Send 11 requests, half aimed at archived agents.
4. Reactivate 5 and send one request to each.

Memory is the median of 3 passes.

### 4.1 History caching

Median latency in ms, hashing encoder ([full tables](results/history_caching/tables.md)):

| Agents × entries | Logs on disk | Cold A / B | Warm A → B | 10% updated A → B | Archived follow-up A → B |
|---|---|---|---|---|---|
| 200 × 40 | 4 MB | 65 / 63 | 52 → 5.0 (10×) | 55 → 11 | 58 → 5.5 |
| 200 × 400 | 20 MB | 216 / 203 | 188 → 6.1 (31×) | 192 → 25 | 183 → 6.0 |
| 1,000 × 40 | 19 MB | 420 / 450 | 344 → 50 (7×) | 308 → 81 | 304 → 50 |
| 1,000 × 400 | 98 MB | 974 / 984 | 901 → 54 (17×) | 918 → 150 | 914 → 55 |
| 5,000 × 40 | 96 MB | 2,382 / 2,997 | 2,279 → 911 (2.5×) | 2,226 → 1,167 | 2,329 → 947 |
| 5,000 × 400 | 492 MB | 6,819 / 7,948 | 6,834 → 1,028 (6.6×) | 5,704 → 1,612 | 5,719 → 1,060 |

MiniLM validation ([full tables](results/history_caching_minilm/tables.md)): warm requests went 112 → 14 ms at 200 × 40 and 1,421 → 62 ms at 1,000 × 400.

**What the numbers show:**
- **Work per request in B:**
  - with nothing changed (warm, archived follow-up, lifecycle + busy): 0 rebuilds, 0 file reads, 0 new embeddings;
  - with x% of agents updated: exactly x% of cards are rebuilt and re-embedded.
- **A** reads every agent's files on every request.
- **Cold requests** cost the same in A and B. The 5,000-agent cold differences are noise: run alternately in one process, both took 2.3–3.0 s.
- **Memory:** B retains 1.2–1.8 KB extra per agent with 40-entry histories and about 2.7 KB with a summary, about 14 MB at 5,000 agents.
- **Correctness:** 456 hashing-encoder requests and 156 MiniLM requests gave identical selections, cards and scores (difference 0).

### 4.2 Roster indexing

Median latency in ms, card cache on in both ([full tables](results/roster_index/tables.md)):

| Agents × entries | Warm A → B | 10% updated A → B | Archived follow-up A → B | Cold A / B |
|---|---|---|---|---|
| 200 × 40 | 9.8 → 3.8 | 11.0 → 10.6 | 4.9 → 4.1 | 83 / 63 |
| 1,000 × 40 | 48.8 → 22.8 (2.1×) | 79 → 73 | 50.1 → 26.4 | 346 / 364 |
| 1,000 × 400 | 53.5 → 27.5 (1.9×) | 152 → 127 | 55.9 → 29.3 | 1,072 / 1,052 |
| 5,000 × 40 | 847 → 127 (6.7×) | 941 → 293 | 815 → 111 | 2,518 / 1,997 |
| 5,000 × 400 | 983 → 132 (7.5×) | 1,351 → 644 | 827 → 140 | 6,613 / 5,939 |

**What the numbers show:**
- **Small rosters:** up to 200 agents the differences are within noise.
- **Index size:** 36 KB at 1,000 agents and 144 KB at 5,000.
- **Correctness:** 456 requests gave identical selections, cards and scores.

### 4.3 Memory offloading

Evaluation design: [diagram](results/offloading/memory_offloading.svg).

Memory is measured after step 3; latencies are medians ([raw results](results/offloading/summary.json)).

| Agents × entries | Retained memory A → B | Saved per archived agent | Steady request A → B | First request after archiving A → B | After reactivation A → B |
|---|---|---|---|---|---|
| 200 × 40 | 1.39 → 1.04 MB | 1.9 KB | 5.2 → 3.9 ms | 4.8 → 4.1 ms | 4.9 → 3.7 ms |
| 200 × 400 | 1.56 → 1.03 MB | 3.0 KB | 5.1 → 3.3 ms | 5.2 → 3.3 ms | 5.1 → 2.5 ms |
| 1,000 × 40 | 6.49 → 4.52 MB | 2.0 KB | 22.2 → 11.8 ms | 23.4 → 12.3 ms | 20.9 → 11.7 ms |
| 1,000 × 400 | 7.50 → 4.51 MB | 3.1 KB | 25.6 → 11.4 ms | 26.1 → 11.8 ms | 25.6 → 14.5 ms |
| 5,000 × 40 | 34.49 → 24.38 MB | 2.0 KB | 151 → 75 ms* | 127 → 149 ms* | 117 → 160 ms* |
| 5,000 × 400 | 39.74 → 24.41 MB | 3.1 KB | 146 → 72 ms | 150 → 72 ms | 151 → 74 ms |

\* The main run's 5,000 × 40 timing pass ran while the machine was under load (steady requests 115 → 129 ms). The steady value shown comes from a separate clean rerun of that size ([rerun_5000x40.json](results/offloading/rerun_5000x40.json)). The other two values are from the main run. Memory matches in both runs.

**What the numbers show:**
- **Memory after step 3:**
  - A keeps cached history and a working-memory object for every agent;
  - B keeps them only for the 20 active agents, plus one embedding per agent and a record of about 0.6 KB per archived agent.
- **Files read per request in B:** at most 5, for archived agents that are selected.
- **Correctness:** every request gave identical selections, cards and scores, and reactivated agents had the same history as before archiving.

## 5. Additional limitations

- **Calibration and evaluation share the agents.** The requests are independent, but the agent world is the routing dataset used for calibration.
- **The threshold separates poorly:** at 0.25 it removes few candidates, so top-k still does most of the context reduction.
- **Simple lifecycle workload:** sequential creation with random follow-ups. It shows that the population stays bounded and history is kept, not behaviour under realistic usage.
- **The soft cap can exceed the limit** while many agents are busy or triggered.
- **Too many tool iterations in D and E:** not fixed here.
- **Performance benchmarks (section 4):**
  - the agents are synthetic, and the hashing encoder stands in for MiniLM (except one MiniLM validation of history caching). The benchmarks show unchanged results and the memory and latency effects, not routing quality;
  - timings come from one machine, and P95 rests on 5–10 requests per workload;
  - the three optimizations were measured in three separate runs at different commits.
- **Memory offloading:**
  - every agent keeps its embedding (about 3 KB), so savings are only 2–3 KB per archived agent;
  - selected archived agents are read from disk for the prompt;
  - after a restart, the first request reads every agent once.

## 6. Reproduce

```bash
python -m server.evals.lifecycle.dataset                   # regenerate scenarios.json (deterministic)
python -m server.evals.lifecycle.simulate                  # lifecycle simulation (deterministic, ~10 s; writes the plot)
python -m server.evals.lifecycle.calibrate                 # threshold calibration (MiniLM, no LLM)
python -m server.evals.lifecycle.evaluate --dry-run        # plumbing check + cost estimate
python -m server.evals.lifecycle.evaluate                  # end-to-end evaluation (paid; --resume <folder> after a stop)

# performance benchmarks (no LLM); write to a new folder to keep the saved results
python -m server.evals.lifecycle.benchmark history-caching --out <folder>
python -m server.evals.lifecycle.benchmark history-caching --real-model --sizes 200,1000 --repeats 6 --out <folder>
python -m server.evals.lifecycle.benchmark roster-index --out <folder>
python -m server.evals.lifecycle.benchmark offloading --out <folder>
python -m server.evals.lifecycle.benchmark report <folder>    # tables.md from a summary.json
```

**How the benchmark reproduces earlier runs:**
- **How it was moved:** `benchmark.py` combines the three benchmarks that produced the saved results. Each experiment switches on only the code state it measured, so it can be rerun on the current code.
- **What matches exactly:** the generated data, request plans, rebuild and read counts, selections, cards and scores, checked on 50–200 agents for every experiment.
- **What does not repeat exactly:** timings and memory vary from run to run.

The routing experiments that compared BM25 and dense retrieval, and the early routing pilot, are not part of the final submission. They remain in git history (`server/evals/routing/` at commit `530f43a`). The summarization evaluation is in `server/evals/summarization/`.
