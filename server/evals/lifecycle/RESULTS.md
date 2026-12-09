# Agent lifecycle and threshold retrieval: final proposed solution

## 1. Problem and proposed solution

Cards and top-k retrieval limit how many agents the interaction agent *sees*. They don't limit how many agents *exist*, and if retrieval misses an agent, the interaction agent may create a duplicate.

**Final proposed solution** (`AGENT_RETRIEVAL=dense_threshold`, `MAX_ACTIVE_AGENTS=N`):
- **One retrieval step over active and archived agents.** Agents scoring cosine ≥ 0.25 (MiniLM) are kept, best first, at most 5. The list may be empty.
- **Each card shows two separate statuses:** `lifecycle="active|archived"` and `status="busy|idle"`.
- **The interaction agent decides** whether to reuse an agent, reactivate an archived one by sending to its name, or create a new one. There is no separate duplicate check and no extra LLM call.
- **Capacity limit:** before an agent is created or reactivated, the least recently used *eligible* agents are archived. Eligible means not busy and with no active or paused trigger.
  - **Soft cap:** if no agent is eligible, the operation still goes ahead and a warning is logged.
  - **Nothing is lost:** archiving only changes the agent's roster status. Logs, working memory and descriptions stay, and reactivation continues the same log.

The earlier configurations are kept for comparison: **A** is the original OpenPoke baseline, **D** is dense top-5 cards (an intermediate experiment).

## 2. Lifecycle simulation (deterministic, no LLM)

**Setup** (`simulate.py`):
- The 200 agents of the routing dataset are created one by one, with 40 seeded follow-ups to earlier agents mixed in: 240 operations.
- Each operation goes through the real `send_message_to_agent`. Only execution is faked.
- **Protected agents:** 2 permanently busy, 1 active trigger, 1 paused trigger. 1 agent with a *completed* trigger must not be protected.
- **Burst:** from creation #120 to #135, the 30 most recently used agents and every new agent are busy.

| Capacity | Max active | Final active | Archived | Reactivations OK | Unsafe archivings | History kept | Over the limit |
|---|---|---|---|---|---|---|---|
| unlimited | 200 | 200 | 0 | – | 0 | 200/200 | – |
| 10 | 26 | 10 | 190 | 32/32 | 0 | 200/200 | 18 operations (burst only) |
| 20 | 36 | 20 | 180 | 30/30 | 0 | 200/200 | 18 operations (burst only) |
| 50 | 50 | 50 | 150 | 21/21 | 0 | 200/200 | 0 |

- **Active count is bounded.** Unlimited grows to 200; a capacity holds the active count at its limit.
- **Over-limit episodes happened only during the burst, when nothing was eligible:** every remaining active agent was busy or had a trigger. Each was cleared at the first creation after the burst.
- **No unsafe archiving:** no busy agent, no agent with an active or paused trigger, and never the target was archived. The completed-trigger agent was archived normally.
- **History preserved:** every agent's log, working memory and description were byte-identical after archiving, and logs continued after reactivation.

## 3. Threshold calibration (calibration data, not an independent evaluation)

**Setup** (`calibrate.py`):
- **Data:** the routing dataset's 36 cases at the 50- and 200-agent roster sizes, 72 instances in total.
- **Recall:** 52 instances need an existing agent and are scored with Recall@5.
- **"New" cases:** 8 instances where no agent fits.
- **Neither:** the other 12 instances, which only allow a clarifying question or only new agents.
- **Selection rule, fixed in advance:** the largest threshold that loses no relevant agent compared with plain top-5.

| Threshold | Recall@5 | Cases missing a relevant agent | Shown per case | Irrelevant per case | Empty on "new" cases |
|---|---|---|---|---|---|
| none (top-5) | 0.981 | 1 | 5.00 | 4.24 | 0% |
| **0.25 (chosen)** | **0.981** | **1** | **4.58** | **3.82** | **0%** |
| 0.30 | 0.962 | 2 | 4.18 | 3.43 | 0% |
| 0.40 | 0.846 | 8 | 2.47 | 1.81 | 50% |
| 0.50 | 0.615 | 20 | 0.82 | 0.32 | 75% |

**Trade-off: the scores overlap.**
- The relevant agent's best score: minimum 0.25, 10th percentile 0.36, median 0.54.
- The best irrelevant score on "new" cases: median 0.41, maximum 0.55.
- A threshold that filters much also drops relevant agents. 0.25 keeps recall, but it only removes about 8% of candidates; top-k does most of the context reduction.

## 4. End-to-end evaluation (real LLM)

**Setup** (`evaluate.py`, `e2e_scenarios.py`):
- **Scenarios:** 15 new requests (not calibration cases) over the routing dataset's 50-agent world:
  - 4 reuse an active agent;
  - 4 need an agent that is archived in E (dormant in A and D);
  - 4 need a new agent;
  - 3 must choose among close look-alikes with the same person, company or topic.
- **What's real:** the interaction agent, prompt construction, MiniLM retrieval, delegation, reactivation and capacity logic.
- **What's mocked:** only execution. Tripwires blocked and counted any execution-agent or Gmail access; there were **0 attempts**.
- **Same conditions for all configurations:** `anthropic/claude-sonnet-5.5` for every configuration, conversation summarization off.
- **E:** `MAX_ACTIVE_AGENTS=20`; the 30 least recently used agents were archived at the start through the real safety checks.

**Dry run** (fake LLM that picks the first listed agent; checks plumbing only, not accuracy, results in `results/e2e-dry-run/`):
- All parts connect.
- In E, the correct agent was ranked first in all 11 scenarios that need an existing agent.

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

**Supplementary metrics:**

| | A | D | E |
|---|---|---|---|
| First-call input tokens | 5,345 | 5,280 | 5,378 |
| Input tokens per scenario | 28,703 | 44,098 | 40,420 |
| LLM calls per scenario | 4.8 | 7.2 | 6.5 |
| LLM latency per scenario | 5.6 s | 7.4 s | 6.9 s |
| Cost (15 scenarios) | $0.93 | $1.42 | $1.30 |

**Findings:**
1. **E matched D's accuracy while keeping only 20 of 50 agents active.**
   - All 4 archived agents were found by retrieval and reactivated by name, never re-created.
   - Each creation or reactivation archived the least recently used eligible agent, so active stayed at 20.
2. **The baseline's only error was a near-duplicate:** the Lufthansa refund request went to "Lufthansa Miles and More" instead of the agent whose history holds that refund case. With names only, there is no history to tell them apart.
3. **Context:** E shows the fewest agents (3.9) and the smallest agent section. At 50 agents the first-call prompt is about the same size in all configurations, because the system prompt dominates and E's prompt has three extra rules. The advantage grows with roster size: see the routing evaluation.
4. **D and E use more tokens per scenario than A,** because they often reach the interaction agent's limit of 8 LLM calls even though every scenario made exactly 1 delegation. The earlier routing pilot showed the same pattern. It comes from the improved prompt or the tool loop, not from retrieval or the lifecycle.

## 5. Limitations

- **Small sample:** 15 end-to-end scenarios, about 4 per type. A single case moves a type's accuracy by 25 points, and A versus E differ by one scenario.
- **Calibration and evaluation share the agents.** The requests are independent, but the agent world is the routing dataset used for calibration.
- **The threshold separates poorly** (see section 3): at 0.25 it removes few candidates, so top-k still does most of the context reduction.
- **Synthetic lifecycle stream:** protected agents and the burst are hand-designed. The simulation checks correctness and safety, not realistic workloads.
- **Mocked execution:** routing is measured, not whether the tasks then succeed.
- **The soft cap can exceed the limit** while many agents are busy or triggered.
- **Too many tool iterations in D and E:** not fixed here (see finding 4).

## 6. Reproduce

```bash
python -m server.evals.lifecycle.simulate                  # section 2 (deterministic, ~15 s)
python -m server.evals.lifecycle.calibrate                 # section 3 (MiniLM, no LLM)
python -m server.evals.lifecycle.evaluate --dry-run        # plumbing check + cost estimate
python -m server.evals.lifecycle.evaluate                  # section 4 (paid; --resume <folder> after a stop)
```

Previous evaluations are unchanged: `server/evals/routing/` (A–D, retrieval-only and pilot) and `server/evals/summarization/`.
