# Problems 2 & 3: Agent creation, reuse and roster overload

> **Note:** this directory contains the preliminary experiments (agent cards, BM25 vs dense retrieval, configurations A–D) and the shared evaluation infrastructure (dataset and harness); the final proposed solution and its evaluation are in [lifecycle/RESULTS.md](../lifecycle/RESULTS.md).

## 1. Problem

Every interaction-agent prompt lists **all execution agents ever created, by name only**:
- **Weak reuse decisions:** the model can't tell what an agent has done or whether it is busy.
- **The roster never shrinks:** prompt size grows with every agent created (Problem 3).
- **Conflicting instructions:** the prompt says both "split tasks into as many parallel calls as possible" and "prefer reusing an existing agent".
- **Fragile identity:** agent names must match exactly. "Email to Sarah" and "email to sarah" become two roster entries that share one log.

## 2. Proposed Solution

| Component | What it does |
|---|---|
| **Agent cards** | Description, last 5 requests, history summary (from Problem 1), last-used time, busy/idle. Built from existing logs; the description is the only new stored field. |
| **Top-k retrieval** | Shows only the 5 most relevant agents. The query is the current message plus the last 5 conversation messages. Two retrievers to compare: BM25 and dense (`all-MiniLM-L6-v2`, with cached embeddings). |
| **Improved delegation prompt** | Reuse for follow-ups or relevant history; create only when nothing fits; one agent by default; parallel only for independent tasks. |
| **Name matching** | Names that map to the same log file are treated as one agent. |

- **The LLM still makes the final routing decision:** there is no similarity threshold.
- **Everything is behind settings,** and the defaults reproduce the original behaviour.

## 3. Evaluation Setup

**Dataset:**
- **Rosters:** synthetic and deterministic, nested at **10, 50 and 200 agents**.
- **Hard distractors:** 13 of them, in the 50- and 200-agent rosters. Each shares a person, company or duty with the right agent; for example, *BrightPath Investor Update* vs *BrightPath Board Update*.
- **Cases:** **36**, of 10 types:

| Scenario types | |
|---|---|
| Reuse | direct, semantic (paraphrased), follow-up (needs the conversation), history (no names, needs the agent's history), dormant, busy |
| Create / split | new task, dependent steps (one agent), independent tasks (parallel) |
| Ask | ambiguous (clarification is the only valid answer) |

Each case lists its valid decisions, and they're the same at every roster size.

**Configurations:**

| | Agents shown | Prompt |
|---|---|---|
| **A** baseline | all, names only | original |
| **B** cards | all, with cards | improved |
| **C** BM25 | top-5, with cards | improved |
| **D** dense | top-5, with cards | improved |

A vs B isolates the effect of the cards and the prompt. B vs C/D isolates the effect of retrieval.

**Metrics:**
- **Recall@5:** whether the right existing agent is among the agents shown.
- **Routing accuracy:** the delegations match a valid decision.
- **Redundant creation:** a new agent was created when one should have been reused.
- **Context size:** supplementary.

**Model:** `anthropic/claude-sonnet-5.5`. Delegated tasks were captured but never executed.

## 4. Key Results

**Retrieval only** (complete: all 36 cases × 3 roster sizes, no LLM):

| Roster | Recall@5 BM25 | Recall@5 dense | Context: all names (A) | Context: all cards (B) | Context: top-5 (C/D) |
|---|---|---|---|---|---|
| 10 | 96.2% | 100% | 3.3k | 4.3k | 3.9k |
| 50 | 92.3% | 100% | 3.7k | 6.9k | 3.8k |
| 200 | 88.5% | 96.2% | 5.3k | **17.7k** | **3.8k** |

Context is the estimated number of tokens in the first LLM request.

**End-to-end routing pilot** (50 agents; **incomplete**, see section 5). Compared pairwise, on the cases both setups completed:

| Common cases | Routing accuracy, A → improved | Redundant creation, A → improved |
|---|---|---|
| A vs **B** (16 cases) | 81.2% → **100%** | 6.2% → **0%** |
| A vs **C** (17 cases) | 82.4% → **100%** | 20.0% (1/5) → **0%** |

**Takeaways:**
1. **Retrieval keeps the prompt flat as the roster grows.** Listing every agent with its card grows the prompt about 4× from 10 to 200 agents. Showing the top 5 stays at about 3.8k tokens across that range.
2. **Dense retrieval held up better than BM25 as the roster grew,** 96% vs 89% Recall@5 at 200 agents. BM25 is caught by distractors that share words, for example *Promotions Inbox Filters* for "did that opt-out work?". Dense sometimes ranks a distractor that shares an entity *first* (*BrightPath Investor Update*, *Priya Nair Reference Check*), though the right agent usually stays in the top 5.
3. **The baseline's errors are over-splitting, wrong distractors and unneeded agents.** It sent one question to 3–4 agents, picked look-alike agents, and created new agents for follow-ups. In these pilot subsets, the improved prompt with cards made none of those errors.
4. **Clarification isn't where the gain comes from:** the baseline also asked for clarification correctly on all 3 ambiguous cases.

## 5. Limitations and Trade-offs

- **The end-to-end evaluation is incomplete.** The OpenRouter credits ran out ($5.88 spent). A finished 36/36 cases, B 16, C 17 and D none.
  - B and C completed *different* case types, so they can't be compared with each other.
  - Dense retrieval has no end-to-end result.
- **Small samples:** 16–17 cases per comparison, a single run, and no temperature control. The results show a direction, not a precise effect size.
- **Retrieval can hide the right agent:** about 4–12% of required agents miss the top 5 at 200 agents. The model then can't reuse that agent, and may create a duplicate.
- **Cards don't include the agents' results.** Facts like an invoice amount are only searchable once a summary exists, which takes 48 or more log entries.
- **Every turn reads every agent's log** to build the cards: about 42 ms at 200 agents, and growing with log size.
- **The dense model is heavy:** about 4.5 s to load, 0.1–0.6 s for the first embedding, and a PyTorch dependency.
- **Additional finding, an excessive tool loop:**
  - After delegating, the interaction agent keeps calling tools: 4.6–5.5 LLM calls per request on average, often hitting the runtime's 8-call limit.
  - It happens in the baseline too.
  - It drove the pilot's cost to 3.6–4.5× the dry-run estimate.
- **The evaluator relies on private internals** (busy tracking, the roster renderer, tool functions), so a refactor could break it.

## 6. Future Improvements

- **Finish the evaluation:** complete B, C and D end to end, all roster sizes, with repeated runs.
- **Richer, cheaper cards:** add key facts from agent results, and cache cards instead of reading every log each turn.
- **Better retrieval:** try hybrid BM25 + dense, and always include agents mentioned in the recent conversation.
- **Fix the tool loop:** end the interaction turn once the work is delegated and the user is informed. This is a separate overload problem.
- **Validate on real usage logs** rather than synthetic rosters only.

---
- **Full results:** `DETAILED_RESULTS.md`.
- **Raw outputs:** `results/retrieval-20261209/` and `results/20261209-105324/`.
- **Reproduce without any LLM calls:**
  - `python -m server.evals.routing.evaluate --retrieval-only`
  - `python -m server.evals.routing.evaluate --report <run> --common --config A --config B`
