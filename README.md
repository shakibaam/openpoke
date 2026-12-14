# OpenPoke: agent overload fix

A fork of [OpenPoke](https://github.com/shlokkhemani/OpenPoke), a multi-agent assistant with one interaction agent that delegates work to persistent execution agents.

In the original, nothing limits how much agent state accumulates. Each execution agent sends its entire history with every LLM call. The interaction agent sees every agent ever created, by name only, and must choose among them with conflicting delegation rules. Agents are never retired. As usage grows, prompts get longer, routing gets harder, and duplicate agents appear.

## Changes

1. **Incremental history summarization.** Once an execution agent's log grows past a threshold, the oldest entries are folded into a running summary, and only the summary and the newest entries are sent to the LLM.
2. **Agent cards, retrieval and clearer delegation.** The interaction agent sees at most 5 relevant agents. Each card shows the agent's description, recent tasks and status, and retrieval picks agents by embedding similarity. A rewritten delegation prompt states when to reuse, create or reactivate an agent.
3. **Agent lifecycle and memory offloading.** `MAX_ACTIVE_AGENTS` is a soft cap: when it is exceeded, the least recently used idle agents are archived, and busy agents and agents with active or paused triggers are never archived, so the cap can be exceeded temporarily. Archived agents keep their files and their embedding, so they stay searchable, and sending one a message reactivates it. Archiving releases only in-memory state that an archived agent does not need (its cached history and working-memory object); that state is reloaded from disk on reactivation. Card history caching and a roster name index keep retrieval fast with thousands of agents.

Summarization is on by default. Retrieval, the new prompt and the lifecycle are off unless enabled in `.env` (below).

## How to run

Requires Python 3.10+, Node.js 18+ and npm 9+.

```bash
git clone -b fix/agent-overload https://github.com/shakibaam/openpoke.git
cd openpoke
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r server/requirements-retrieval.txt   # backend + sentence-transformers (dense retrieval)
npm install --prefix web
cp .env.example .env
```

In `.env`, set the API keys:
- `OPENROUTER_API_KEY` from [openrouter.ai](https://openrouter.ai/);
- `COMPOSIO_API_KEY` and `COMPOSIO_GMAIL_AUTH_CONFIG_ID` from [composio.dev](https://composio.dev/) (Gmail).

Then add these lines to turn on the proposed solution (the configuration that was evaluated):

```
AGENT_RETRIEVAL=dense_threshold
AGENT_RETRIEVAL_THRESHOLD=0.25
DELEGATION_PROMPT=improved
AGENT_NAME_MATCHING=slug
MAX_ACTIVE_AGENTS=20
```

The MiniLM model (about 90 MB) downloads on first use.

```bash
python -m server.server --reload     # terminal 1: backend on :8001
npm run dev --prefix web             # terminal 2: web UI on http://localhost:3000
```

To use Gmail, open *Settings → Gmail* in the web UI and connect an account.

[DEMO.md](DEMO.md) is a step-by-step live walkthrough. It uses `server/demo/demo.env`, with small limits so archiving and summarization happen within a few messages, and with read-only Gmail.

## Tests and evaluations

### Functional testing (unit tests)

Implementation correctness: 124 tests, all passing. They need no LLM, network or embedding model: LLM calls and the encoder are faked, and agent files are real files in a temporary folder.

| Area | What is tested | Files |
|---|---|---|
| Summarization | oldest entries folded into the summary at the threshold, recent entries kept raw, LLM failure keeps the previous summary, only registered agents are summarized | [test_history_summarization](server/tests/test_history_summarization.py), [test_summarization_scope](server/tests/test_summarization_scope.py) |
| Cards and retrieval | cards built from log, roster and working memory; name matching; BM25 and dense ranking; threshold over active and archived agents; original roster when retrieval is off | [test_agent_routing](server/tests/test_agent_routing.py), [test_dense_threshold](server/tests/test_dense_threshold.py) |
| Lifecycle | archive and reactivate without losing files, busy agents and agents with active or paused triggers protected, LRU capacity limit and soft cap, busy tracking through failures and cancellation | [test_agent_lifecycle](server/tests/test_agent_lifecycle.py), [test_agent_capacity](server/tests/test_agent_capacity.py), [test_busy_tracking](server/tests/test_busy_tracking.py) |
| Caching and indexing | card history rebuilt only when an agent's files change, with cards and scores identical to uncached; roster index agrees with linear lookups | [test_card_cache](server/tests/test_card_cache.py), [test_roster_index](server/tests/test_roster_index.py) |
| Memory offloading | archiving releases cached history and working memory but keeps files and embeddings, retrieval results match the reference, history restored on reactivation | [test_offloading](server/tests/test_offloading.py) |
| Demo and Gmail | demo settings, read-only Gmail, Composio connect fix | [test_demo_settings](server/tests/test_demo_settings.py), [test_gmail_connect](server/tests/test_gmail_connect.py) |

```bash
pip install pytest
python -m pytest server/tests -q
```

### Evaluations

Measure whether the changes improve the agent system.

| Evaluation | What it measures | LLM | Results |
|---|---|---|---|
| History summarization | Whether summarizing old history keeps facts and answer accuracy while shrinking the prompt (3 agents, 30 questions) | real | [results](server/evals/summarization/RESULTS.md#3-evaluation) |
| Lifecycle simulation | Whether `MAX_ACTIVE_AGENTS` keeps the active population bounded over 240 operations, and archived agents are reactivated with their history intact | none | [results](server/evals/lifecycle/RESULTS.md#2-lifecycle-simulation-deterministic-no-llm) |
| Retrieval threshold calibration | Recall and number of agents shown at each similarity threshold, used to choose 0.25 | none (MiniLM) | [results](server/evals/lifecycle/RESULTS.md#5-threshold-calibration-minilm-no-llm) |
| End-to-end routing | Routing accuracy, reactivation and prompt size of the proposed system against the original, on 15 scenarios with the real interaction agent (execution mocked) | real | [results](server/evals/lifecycle/RESULTS.md#3-end-to-end-evaluation-real-llm) |

### Performance benchmarks

Measure the cost of retrieval as the number of agents grows. Synthetic agents (50–5,000, with 40 or 400 log entries), no LLM; each optimization is compared with the code just before it on identical data, and retrieval results are checked to be identical.

| Optimization | What it measures | Results |
|---|---|---|
| History caching | Retrieval latency when card history is cached and rebuilt only when an agent's files change | [results](server/evals/lifecycle/DETAILED_RESULTS.md#41-history-caching) |
| Roster indexing | Retrieval latency with name-indexed roster lookups instead of scanning the roster | [results](server/evals/lifecycle/DETAILED_RESULTS.md#42-roster-indexing) |
| Memory offloading | Memory retained after archiving, and that retrieval results and reactivated history are unchanged | [results](server/evals/lifecycle/RESULTS.md#memory-offloading) |

Summary of all three: [lifecycle RESULTS.md](server/evals/lifecycle/RESULTS.md#4-performance-optimizations-synthetic-no-llm).

### View saved results

Prints the saved results as tables. Read-only: no LLM calls, nothing is rerun.

```bash
python -m server.evals.show                 # all evaluations
python -m server.evals.show e2e             # or: summarization, simulation, calibration, performance
```

### Reproduce results

Outputs go to `/tmp/openpoke-evals`, so the saved results stay untouched.

```bash
# no LLM calls
python -m server.evals.lifecycle.simulate --out /tmp/openpoke-evals/simulation
python -m server.evals.lifecycle.calibrate --out /tmp/openpoke-evals/calibration
python -m server.evals.lifecycle.benchmark offloading --out /tmp/openpoke-evals/offloading   # also: history-caching, roster-index

# paid OpenRouter calls; add --dry-run for a free check with a fake LLM
python -m server.evals.summarization.evaluate --out /tmp/openpoke-evals/summarization
python -m server.evals.lifecycle.evaluate --out /tmp/openpoke-evals/e2e
```

Each RESULTS.md links to its detailed results and full reproduction commands.

## License

MIT, see [LICENSE](LICENSE).
