# Detailed results: agent lifecycle and threshold retrieval

The full metrics and details behind [RESULTS.md](RESULTS.md). All numbers come from the same runs; nothing here was rerun.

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
1. **Context:** at 50 agents the first-call prompt is about the same size in all configurations, because the system prompt dominates and E's prompt has three extra rules. The advantage grows with roster size: see the routing evaluation.
2. **Tokens:** D and E use more tokens per scenario than A, because they often reach the interaction agent's limit of 8 LLM calls even though every scenario made exactly 1 delegation. The earlier routing pilot showed the same pattern. It comes from the improved prompt or the tool loop, not from retrieval or the lifecycle.

## 4. Additional limitations

- **Calibration and evaluation share the agents.** The requests are independent, but the agent world is the routing dataset used for calibration.
- **The threshold separates poorly:** at 0.25 it removes few candidates, so top-k still does most of the context reduction.
- **Simple lifecycle workload:** sequential creation with random follow-ups. It shows that the population stays bounded and history is kept, not behaviour under realistic usage.
- **The soft cap can exceed the limit** while many agents are busy or triggered.
- **Too many tool iterations in D and E:** not fixed here.

## 5. Reproduce

```bash
python -m server.evals.lifecycle.simulate                  # lifecycle simulation (deterministic, ~10 s; writes the plot)
python -m server.evals.lifecycle.calibrate                 # threshold calibration (MiniLM, no LLM)
python -m server.evals.lifecycle.evaluate --dry-run        # plumbing check + cost estimate
python -m server.evals.lifecycle.evaluate                  # end-to-end evaluation (paid; --resume <folder> after a stop)
```

Previous evaluations are unchanged: `server/evals/routing/` (A–D, retrieval-only and pilot) and `server/evals/summarization/`.
