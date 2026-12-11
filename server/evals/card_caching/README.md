# AgentCard caching benchmark: methodology

**Question.** With `dense_threshold` retrieval, every interaction-agent turn builds a card for every agent, active
and archived. Building a card reads the agent's whole `.log` file and its `.memory` file. Does caching each card's
history part reduce retrieval latency without changing what retrieval returns?

## Configurations

| | Card history | Embeddings |
|---|---|---|
| **A**, before this change | rebuilt from the files on every request (`build_cards(..., cached=False)`) | cached per agent, re-embedded when the document hash changes |
| **B**, this change | cached per agent and rebuilt only when the `.log` or `.memory` signature changes | same as A |

Both configurations run the real `select_agents()` in `dense_threshold` mode with the evaluated solution's
settings: threshold 0.25 and top 5. The benchmark does not change any retrieval threshold or lifecycle policy.

## Data

Synthetic agents are written to a temporary folder; `server/data` is never read or written.

- **Populations:** 50, 200, 1,000 and 5,000 agents. The last 20 are active (`MAX_ACTIVE_AGENTS=20`); the rest are
  archived.
- **History length:** 40 or 400 log entries per agent. The entries cycle through request, action, tool response
  (500 characters, the app's truncation limit) and response.
- **`.memory` files:** written as the app writes them. Agents with at least 48 entries (threshold 40 + tail 8) have a
  1,000-character summary plus the last 8 entries. Shorter histories mirror all of their entries.
- **Determinism:** the dataset is built once per size, and each configuration gets a byte-identical copy. All
  timestamps are fixed, so the cards of A and B can be compared exactly.

## Workloads

The same seeded request sequence is used for both configurations. Each request targets one agent with a follow-up
query naming its project and topic. Unless noted otherwise, each workload has 10 requests; with 5,000 agents it has
5.

| Workload | Before each request |
|---|---|
| `cold` | All in-process caches are cleared: cards, embeddings and working-memory objects. At least 3 requests. |
| `warm` | Nothing changes. |
| `update_1pct`, `update_5pct`, `update_10pct` | 1%, 5% or 10% of agents (random) get a new request and response in `.log` and `.memory`. |
| `archived_followup` | Nothing changes; the target is an agent that is archived. |
| `lifecycle_busy` | 5 active agents are archived, 5 archived agents are reactivated, and 3 agents are marked busy. No history changes. |

## Measurements

- **Latency:** the wall time of `select_agents()`, which covers card building, embedding and ranking. The benchmark
  reports the median and P95.
- **Work counters**, counted by wrapping the functions:
  - cards built;
  - cards rebuilt (calls to `_read_history`);
  - full `.log` reads (`iter_entries`);
  - full `.memory` reads (`load_summary_state`);
  - agent documents embedded (the query embedding is excluded).
- **Hit rate:** 1 − rebuilt ÷ built.
- **Memory:** measured with `tracemalloc` in a separate pass, so it does not slow the timed runs. It records:
  - the peak during one cold request;
  - the peak during one warm request;
  - the memory still held afterwards ("retained").
- **Correctness:** A and B are compared on every request:
  - the selected agent names and order;
  - a hash of the full selected `AgentCard` objects;
  - the maximum difference in similarity scores;
  - whether the target agent was among the selected agents.

## Encoders

- **Offline run (all sizes):** a deterministic hashing bag-of-words encoder that produces 384 dimensions, the same as
  MiniLM.
- **Validation run (smaller sizes):** the real `all-MiniLM-L6-v2` model. The model is loaded and warmed up before
  timing.

No LLM calls are made.

## Limits

- **Operating-system file cache:** files are read from the OS page cache after the first read. "Cold" therefore
  means cold in-process caches, not a cold disk. A cold disk would make A slower still.
- **Update targets:** updates hit random agents, archived ones included. In the app, only agents that run get new
  history.
- **P95:** each workload has 10 requests (5 with 5,000 agents), so P95 is close to the maximum.

## Reproduce

```bash
python -m server.evals.card_caching.benchmark --out server/evals/card_caching/results/offline
python -m server.evals.card_caching.benchmark --real-model --sizes 200,1000 --entries 40,400 \
    --out server/evals/card_caching/results/minilm      # needs requirements-retrieval.txt
python -m server.evals.card_caching.report server/evals/card_caching/results/offline
python -m server.evals.card_caching.benchmark --baseline linear-roster \
    --out server/evals/card_caching/results/roster_index   # roster index: linear (A) vs indexed (B) lookups
```

`results/offline` and `results/minilm` were measured with the card cache (commit `9fca6b4`), before the roster
index (commit `c9bbd9e`). To reproduce them exactly, run the first two commands at `9fca6b4`. `results/roster_index`
was measured with both changes.

Raw per-request results are in `results/*/requests.jsonl`, aggregates in `results/*/summary.json`, and tables in
`results/*/tables.md`.
