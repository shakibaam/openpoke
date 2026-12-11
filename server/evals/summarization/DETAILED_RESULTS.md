# Detailed results: execution history summarization

The full metrics and details behind [RESULTS.md](RESULTS.md). All numbers come from the full run in `results/20261209-162701/`; nothing was rerun.

## 1. Solution details

- **Threshold:** once **40** new log entries have built up beyond the 8 most recent (at least 48 unsummarized entries), the oldest 40 are folded into the agent's summary, together with the previous summary.
- **Prompt:** saved summary, then the **raw log entries after the last summarized entry**.
- **Source of truth:** the original log stays complete; the summary only changes what goes into the prompt.
- **Runs in the background,** per agent, with its own on/off setting. Clearing logs clears the summaries.
- **Why not truncation** (preserved as the Git tag `baseline/history-truncation`): it is cheaper, but it drops old facts by design. Summarization keeps them in compressed form and reuses code the project already has.
- **Tests:** 10 functional tests in `server/tests/test_history_summarization.py`.

## 2. Dataset (`dataset.py`)

- **3 synthetic scenarios** (`sarah_q3_report`, `acme_supply_contract`, `brightpath_board_update`). Each is one long-lived agent with **30 requests × 8 log entries** (240 entries, about 40k characters), written in the real log format.
- **39 planted facts** (13 per scenario): 30 in the older part of the log that gets summarized, 9 in the recent raw part.
- **30 questions** (10 per scenario) of 6 types:

| Question type | Tests | Questions |
|---|---|---|
| old fact / recent fact | recall from the summarized part vs the raw part | 6 / 6 |
| temporal | the latest value, not an outdated one | 6 |
| task status | whether something is pending or done | 6 |
| multi-fact | combining two facts | 3 |
| unanswerable | answering "UNKNOWN" instead of guessing | 3 |

## 3. Setup (`evaluate.py`)

- **Baseline:** full history (original behaviour). **Proposed:** summarization with threshold 40 and tail 8 (5 summarization steps per scenario).
- **Same setup for both:** the real execution-agent prompt, tools disabled, `anthropic/claude-sonnet-5.5` for answering and summarizing.
- **Fact retention:** the fact's value still appears in the prompt the agent sees (exact string check, no LLM).
- **Answer accuracy:** exact match after normalisation.
- **History size:** characters of history in the prompt (summary + raw entries).
- **Full run:** all 3 scenarios, both configurations, no API errors.

## 4. Full results

| Metric | Baseline | Proposed |
|---|---|---|
| Fact retention, older facts (30) | 100% | 100% |
| Fact retention, recent facts (9) | 100% | 100% |
| Older facts found inside the summary itself | – | 100% |
| Answer accuracy, answerable questions (27) | 100% | 100% |
| Correct "UNKNOWN" on unanswerable questions (3) | 100% | 100% |
| Stale (outdated) answers | 0 | 0 |
| Mean history size (characters) | 39,799 | 17,964 (−54.9%) |
| Mean summary size (characters) | – | 11,664 |
| Question input tokens, mean per question | 18,547 | 8,688 (−53.2%) |
| Question latency, mean | 0.90 s | 0.81 s |
| Question cost (30 questions) | $1.12 | $0.53 |
| Summarization calls / cost | 0 / $0 | 15 / $0.53 |
| **Total cost** | **$1.12** | **$1.06 (−5.2%)** |

**Accuracy by question type:** 100% for both configurations in every type (old fact, recent fact, temporal, task status, multi-fact, unanswerable).

**Summarization steps** (history characters in the prompt after each step):

| Scenario | Start | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | Final summary |
|---|---|---|---|---|---|---|---|
| sarah_q3_report | 39,896 | 35,776 | 32,140 | 27,845 | 23,482 | 18,751 | 12,497 |
| acme_supply_contract | 39,755 | 35,658 | 32,078 | 27,752 | 23,128 | 18,257 | 11,959 |
| brightpath_board_update | 39,745 | 35,612 | 31,433 | 26,878 | 22,009 | 16,883 | 10,537 |

**Findings:**
1. **History more than halved with no measured loss.** All 30 older facts survived inside the summary itself, and every question was answered correctly, including all 3 unanswerable ones ("UNKNOWN", no hallucination).
2. **Cheaper per question.** Question input tokens dropped by 53.2%. Including the summarization calls, the total cost was 5.2% lower ($1.06 vs $1.12). Summarization costs about $0.18 per agent, which pays for itself after about 9 questions on the same history.
3. **The summary keeps growing,** by about 1.9–2.7k characters per step, to 11.7k on average. Summarization slows history growth (roughly 2:1) but doesn't cap it.

## 5. Limitations

- **Small dataset:** 3 synthetic scenarios, 39 facts and 30 questions. With both setups at 100%, a small loss in accuracy wouldn't show up.
- **Moderate history length:** about 40k characters per agent. Much longer histories were not tested.
- **No hard size limit:** for very long-lived agents, the summary itself can grow large.
- **The summary lags behind:** it runs in the background, so the latest requests may not be summarized yet.
- **The cut point is by entry count,** so a summary step can split a request.
- **Extra LLM call per 40 entries,** and a summary could drop or invent facts. Not observed here, but the sample is small.
- **Retention is measured by exact string match:** it checks that the value is present, not that it's correctly attributed.

## 6. Future improvements

- Bound the summary by re-summarizing it past a size limit, with a truncation cap as a safety net.
- Cut at request boundaries instead of a fixed entry count.
- Use a cheaper model for summarization, and test longer and real histories.

## 7. Raw outputs and reproduction

- **Raw outputs:** `results/20261209-162701/` (`metrics.json`, `runs.json`, `predictions.jsonl`, `llm_calls.json`, plus the `completed_runs.jsonl` checkpoint and `run_settings.json`). The earlier 1-scenario pilot is in `results/20261208-223642/`.
- **Re-print without LLM calls:** `python -m server.evals.summarization.evaluate --report server/evals/summarization/results/20261209-162701` (recomputes that folder's `metrics.json` in place).
