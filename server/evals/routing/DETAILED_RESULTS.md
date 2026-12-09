# Agent routing evaluation (Problems 2 & 3): results

## What was compared

| Setup | Agents shown to the interaction agent | Delegation prompt | Name matching |
|---|---|---|---|
| A baseline | all agents, names only | original | exact (original) |
| B cards | all agents, with description, recent tasks, summary, last used, busy/idle | improved | slug |
| C BM25 | top-5 agents by BM25, with the same details | improved | slug |
| D dense | top-5 agents by MiniLM (`all-MiniLM-L6-v2`), with the same details | improved | slug |

**Dataset** (`scenarios.json`, deterministic):
- **Rosters:** nested sets of 10, 50 and 200 agents.
- **Distractors:** the 50- and 200-agent rosters include 13 hard distractors. Each shares a person, company, project or duty with a correct agent; for example, BrightPath Investor Update vs BrightPath Board Update.
- **Cases:** 36 cases of 10 types: direct, semantic, follow-up, history, dormant, ambiguous, busy, new, dependent and independent.
- **Ground truth:** each case lists its valid decisions (reuse a specific agent, create a new one, or ask for clarification). They are the same at every roster size.

**Main metrics:**
- **Recall@5:** share of required existing agents that appear among the agents shown.
- **Routing accuracy:** the delegations match one valid decision.
- **Redundant creation rate:** among cases where an existing agent must be reused, the share that created a new agent.

**Supplementary:** context size (tokens).

## 1. Retrieval-only evaluation (complete, no LLM)

`results/retrieval-20261209/` contains all 36 cases at all 3 roster sizes:

| Roster | Recall@5 C BM25 | Recall@5 D dense | Context A | Context B | Context C | Context D |
|---|---|---|---|---|---|---|
| 10 | 96.2% | 100% | 3.3k | 4.3k | 3.9k | 3.9k |
| 50 | 92.3% | 100% | 3.7k | 6.9k | 3.8k | 3.8k |
| 200 | 88.5% | 96.2% | 5.3k | **17.7k** | 3.8k | 3.8k |

- **How the numbers were measured:**
  - Recall@5 is over the 26 cases that require at least one existing agent. A and B show every agent, so their recall is 100% by construction.
  - Context is the estimated size of the first LLM request (characters ÷ 4): system prompt, tool schemas and message.
- **Scalability:** listing every agent with its details (B) grows the prompt about 4× from 10 to 200 agents. With retrieval (C and D) it stays at about 3.8k tokens across the measured roster sizes (10–200 agents).
- **Recall@1** (in `retrieval_metrics.json`): C 83% → 71% and D 92% → 79% from 10 to 200 agents.
- **Observed retrieval failures** (no tuning was done to fix them):
  - **Hard distractors win:**
    - "Did the CFO send the revenue figures for the directors' presentation?" ranks BrightPath *Investor* Update first under dense.
    - "Has the candidate Priya…" ranks Priya Nair *Reference Check* first under dense; BM25 ranks other Priya or Sarah agents first.
    - "When is my next cleaning?" ranks Dental *Insurance Claim* first under both retrievers, at 50 and 200 agents (that distractor isn't in the 10-agent roster).
  - **BM25 matches words, not meaning:** "Did that opt-out work?" ranks Promotions Inbox Filters first. At 200 agents, the "candidate Priya" case misses the top 5 entirely.
  - **The agent details have a gap:** they include requests and the summary but not the agents' results. "Has the $14,200 one been paid yet?" depends on an amount that appears only in an agent result. BM25 misses the right agent's top 5 at every roster size. Dense finds it in the top 5 at 10 and 50 agents (never first) and misses it at 200. A summary would contain the amount, but one exists only after 48 or more log entries.

## 2. End-to-end routing pilot (incomplete: API budget)

`results/20261209-105324/` covers the 50-agent roster with `anthropic/claude-sonnet-5.5`. The delegated tasks were captured but not executed.

**The run stopped early because the OpenRouter credits ran out** (HTTP 402, `in_flight_budget_exhausted`):

| Setup | Cases completed |
|---|---|
| A | 36/36 |
| B | 16/36 |
| C | 17/36 |
| D | 0/36 |

- **$5.88 was spent.** No further paid runs were made, so dense retrieval (D) has no end-to-end result.
- **API errors are excluded,** not scored as wrong answers.

The failures split the cases into disjoint blocks:
- **B** completed the first 15 cases plus one busy case: direct, semantic, follow-up and history.
- **C** completed the last 17: busy, ambiguous, new, dependent and independent.

Only one case was completed by all three setups, so a three-way comparison isn't meaningful. The fair comparisons are **pairwise, on the cases both setups completed** (`common_comparison_AB.json`, `common_comparison_AC.json`):

| Common cases | Metric | A baseline | Improved |
|---|---|---|---|
| A vs **B** (16 cases) | Routing accuracy | 81.2% | **100%** |
| | Redundant creation | 6.2% (1/16) | **0%** |
| A vs **C** (17 cases) | Recall@5 | 100% (all shown) | 100% |
| | Routing accuracy | 82.4% | **100%** |
| | Redundant creation | 20.0% (1/5) | **0%** |

**Where the baseline goes wrong** (6 errors across the two comparisons):
- **It sends one request to several agents:**
  - "Has the $14,200 one been paid yet?" went to four invoice agents.
  - "The candidate Priya…" went to three hiring agents.

  This is consistent with the original prompt's "split into as many concurrent calls as possible".
- **It picks the wrong distractor:**
  - The Lufthansa refund went to *Miles and More*.
  - Priya's interview slot went to *Reference Check*.
- **It creates agents it doesn't need:**
  - "Has legal finished looking at the new terms?" got a new agent.
  - "Put the pipeline numbers into the board update draft" also got a new agent instead of the existing board-update agent.

- **Clarification is not where the gain comes from:** the baseline also asked for clarification correctly on all 3 ambiguous cases (in A's full run). The improvement comes from reusing the right agent and not splitting one request across several agents.

**Caveats:**
- **Small samples:** 16–17 cases per comparison, one run, and no temperature control. 100% vs 81–82% is a clear direction, not a precise effect size.
- **B and C can't be compared with each other,** and the cost per request isn't comparable either, because the two subsets contain different case types.

## 3. Additional finding: excessive tool iterations

The interaction agent often keeps calling tools after it has delegated: it sends status messages and waits again while the work runs in the background. The loop continues until the runtime's limit, `MAX_TOOL_ITERATIONS = 8`.

| Setup | Cases | Mean LLM calls per request | Cases hitting the 8-call limit ("Reached tool iteration limit without final response") |
|---|---|---|---|
| A | 36 | 5.5 | 10 |
| B | 16 | 4.6 | 2 |
| C | 17 | 5.4 | 5 |

- **It appears with the unmodified runtime and original prompt:** the baseline (A) shows it too. It was observed with delegated tasks stubbed out, not on a live server.
- **It drives the cost:** input tokens per request were 3.6–4.5× the dry-run estimate for a two-call decision (A 4.5×, B 3.6×, C 4.3×), and they dominate the measured cost.
- **Effect on routing scores:** delegations are captured whenever they happen during the loop, so scoring includes any made in later iterations. Which tools were called in each iteration was not recorded, so it isn't verified that all delegations happen early. Two cases that hit the limit made 2 delegations, both independent-task cases where 2 were expected.
- **It belongs on the agent-overload list:** it is a separate problem from routing and should be addressed separately.

## 4. Other limitations

- **Building the agent details reads every agent's log on every turn:** this applies whenever retrieval is on (B, C, D). Warm latency for the `<active_agents>` section is about 42 ms at 200 agents for B/C. It grows with roster size and log length, because Problem 1's summarization bounds the prompt but not the log files.
- **The evaluator relies on private internals:**
  - `ExecutionBatchManager._pending`, to mark agents busy.
  - `_render_active_agents_section`, to time retrieval and record the agents shown.
  - The tools' module-level functions, replaced to capture delegations and replies.
  - `_cost` from the summarization evaluator.

  A refactor of those internals could break the evaluator without breaking production code.

## Reproduce (no LLM calls)

```bash
python -m server.evals.routing.evaluate --retrieval-only
python -m server.evals.routing.evaluate --report server/evals/routing/results/20261209-105324 --common --config A --config B
python -m server.evals.routing.evaluate --report server/evals/routing/results/20261209-105324 --common --config A --config C
```
