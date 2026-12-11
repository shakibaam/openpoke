# Agent lifecycle and threshold retrieval: results

Full metrics and details: [DETAILED_RESULTS.md](DETAILED_RESULTS.md).

## 1. Problem and proposed solution

Cards and top-k retrieval limit how many agents the interaction agent *sees*, but not how many *exist*. If retrieval misses an agent, the interaction agent may create a duplicate.

**Proposed solution** (`AGENT_RETRIEVAL=dense_threshold`, `MAX_ACTIVE_AGENTS=N`):
- **One retrieval step over active and archived agents:** cosine ≥ 0.25 (MiniLM), best first, at most 5; the list may be empty.
- **Cards show** `lifecycle="active|archived"` and `status="busy|idle"`. The interaction agent decides to reuse, reactivate (by sending to the archived name) or create. No extra LLM call.
- **Capacity limit:** before a creation or reactivation, the least recently used *eligible* agents (not busy, no active or paused trigger) are archived. Soft cap: if none is eligible, the operation proceeds with a warning.
- **Nothing is lost:** archiving only changes the roster status; log, working memory and description stay.

Compared with **A**, the original OpenPoke system (all agents shown by name, no lifecycle).

## 2. Lifecycle simulation (deterministic, no LLM)

**Question:** does the active population stay bounded, and can archived agents be reused with their history intact?

![Lifecycle simulation methodology](results/lifecycle/methodology.svg)

![Active agents as more agents are created](results/lifecycle/active_agents.svg)

- **90% fewer active agents:** after 200 creations, 200 are active without a limit versus **20** with `MAX_ACTIVE_AGENTS=20` (180 archived).
- **30/30 successful reactivations:** every follow-up to an archived agent reactivated it under the same name, never re-created it.
- **200/200 history preserved:** log, working memory and description intact for every agent at the end.

## 3. Threshold calibration (MiniLM, no LLM)

**Method:** 36 routing cases at 50 and 200 agents (72 instances). Recall@5 is measured on the 52 instances that need an existing agent.
**Selection rule, fixed in advance:** the largest threshold that loses no relevant agent compared with plain top-5.

| Threshold | Recall@5 | Cases missing a relevant agent | Shown per case | Irrelevant per case | Empty on "new" cases |
|---|---|---|---|---|---|
| none (top-5) | 0.981 | 1 | 5.00 | 4.24 | 0% |
| **0.25 (chosen)** | **0.981** | **1** | **4.58** | **3.82** | **0%** |
| 0.30 | 0.962 | 2 | 4.18 | 3.43 | 0% |
| 0.40 | 0.846 | 8 | 2.47 | 1.81 | 50% |
| 0.50 | 0.615 | 20 | 0.82 | 0.32 | 75% |

**Why 0.25:** it is the largest threshold with the same recall as top-5. Higher thresholds start dropping relevant agents, because relevant and irrelevant scores overlap.

## 4. End-to-end evaluation (real LLM)

**Setup:** 15 new scenarios × 2 configurations (A baseline, E proposed) = 30 runs over a 50-agent world: 4 reuse an active agent, 4 need an archived/dormant agent, 4 need a new agent, 3 choose among look-alikes. Real interaction agent, retrieval, delegation and lifecycle logic; execution mocked (0 external action attempts). Same model for all configurations. E uses `MAX_ACTIVE_AGENTS=20`.

![End-to-end evaluation methodology](results/e2e-20261209-183547/methodology_baseline_vs_proposed.svg)

| Metric | A baseline | E proposed |
|---|---|---|
| **Routing accuracy** | 93.3% (14/15) | **100%** (15/15) |
| **Correct reuse of older agents (4 scenarios)** | 75% | **100%** |
| **Agents shown** per request | 50 | **3.9** |
| **Size of agent information shown to the Interaction Agent** (characters) | 2,079 | **1,144** |
| **Active agents** (mean / max) | 50.3 / 51 | **20 / 20** |

*Older agents:* in the baseline these 4 agents remain active (just not recently used); in the proposed system they start archived and must be found by retrieval and reactivated.

An intermediate configuration (**D**: dense top-5 cards, no threshold or lifecycle) was also run on the same 15 scenarios; its results are in [DETAILED_RESULTS.md](DETAILED_RESULTS.md).

**Main findings:** E kept only 20 of 50 agents active and showed 3.9 agents per request instead of 50, with a smaller agent context, while routing every scenario correctly (15/15 vs 14/15). All 4 archived agents were found by retrieval and reactivated, never re-created. The baseline's only error was a near-duplicate (a Lufthansa refund routed to "Lufthansa Miles and More"): with names only, there is no history to tell them apart.

## 5. Limitations

- **Small dataset:** 15 end-to-end scenarios, about 4 per type; A and E differ by one scenario.
- **Mocked execution:** routing is measured, not whether the tasks then succeed.
- **Total tokens and cost did not decrease:** E uses more input tokens per scenario than A (40,420 vs 28,703) and cost more ($1.30 vs $0.93 for 15 scenarios), because of extra tool iterations, not retrieval or the lifecycle.

More limitations, the full metric tables and reproduction commands are in [DETAILED_RESULTS.md](DETAILED_RESULTS.md).
