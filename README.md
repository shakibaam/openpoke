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

```bash
pip install pytest
python -m pytest server/tests -q
```

Results: [summarization](server/evals/summarization/RESULTS.md) · [lifecycle, retrieval threshold, end-to-end routing, performance](server/evals/lifecycle/RESULTS.md)

### View saved results

Prints the saved results as tables. Read-only: no LLM calls, nothing is rerun.

```bash
python -m server.evals.show                 # all evaluations
python -m server.evals.show e2e             # or: summarization, simulation, calibration, performance
```

### Reproduce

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
