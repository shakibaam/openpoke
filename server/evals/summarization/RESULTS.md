# Problem 1: Unbounded execution-agent history

## 1. Problem

Every LLM call by an execution agent puts the agent's **entire execution log** into the system prompt: every request, tool call, tool result and response, forever.
- **Growing cost:** a long-lived agent pays more tokens, cost and latency on every call.
- **Context limit:** the agent eventually runs into the model's context limit.
- **Noise:** old, irrelevant tool output dilutes the context.

## 2. Proposed Solution

**Reuse OpenPoke's existing conversation-summarization mechanism, per execution agent.**
- **Threshold:** once **40** new log entries have built up beyond the 8 most recent, the oldest 40 are folded into the agent's summary, together with the previous summary.
- **Prompt:** saved summary, then the **raw log entries after the last summarized entry**.
- **Source of truth:** the original log stays complete; the summary only changes what goes into the prompt.
- **Runs in the background,** per agent, with its own on/off setting. Clearing logs clears the summaries.
- **Why not truncation** (kept on a separate branch): it is cheaper, but it drops old facts by design. Summarization keeps them in compressed form and reuses code the project already has.
- **Tests:** 10 functional tests in `server/tests/test_history_summarization.py`.

## 3. Dataset

- **3 synthetic scenarios** (`sarah_q3_report`, `acme_supply_contract`, `brightpath_board_update`). Each is one long-lived agent with **30 requests × 8 log entries** (240 entries, about 40k characters), written in the real log format.
- **39 planted facts** (13 per scenario): 30 in the older part of the log that gets summarized, 9 in the recent raw part.
- **30 questions** (10 per scenario) of 6 types:

| Question type | Tests |
|---|---|
| old fact / recent fact | recall from the summarized part vs the raw part |
| temporal | the latest value, not an outdated one |
| task status | whether something is pending or done |
| multi-fact | combining two facts |
| unanswerable | answering "UNKNOWN" instead of guessing |

## 4. Evaluation Methodology

- **Baseline:** full history (original behaviour).
- **Proposed:** summarization with threshold 40 and tail 8 (5 summarization steps per scenario).
- **Same setup for both:** the real execution-agent prompt, tools disabled, `anthropic/claude-sonnet-5.5` for answering and summarizing.
- **Primary metrics:**
  - **Fact retention:** the fact's value still appears in the prompt the agent sees.
  - **Answer accuracy:** exact match after normalisation.
  - **History size:** characters of history in the prompt (summary + raw entries).
- **Full run:** all 3 scenarios, both configurations, no API errors.

## 5. Key Results

| Metric | Baseline | Proposed |
|---|---|---|
| Fact retention (39 facts) | 100% | 100% |
| Answer accuracy (30 questions) | 100% | 100% |
| Mean history size (characters) | 39,799 | 17,964 (**−54.9%**) |

**Key findings:**
1. **History more than halved with no measured loss.** All 30 older facts survived inside the summary itself, and every question was answered correctly, including all 3 unanswerable ones ("UNKNOWN", no hallucination).
2. **Cheaper per question.** Question input tokens dropped by 53.2%. Including the summarization calls, the total cost was 5.2% lower ($1.06 vs $1.12). Summarization costs about $0.18 per agent, which pays for itself after about 9 questions on the same history.
3. **The summary keeps growing,** by about 1.9–2.7k characters per step, to 11.7k on average. Summarization slows history growth (roughly 2:1) but doesn't cap it.

Supplementary metrics (tokens, latency, cost, results by question type and per summarization step) are in `metrics.json` and `runs.json`.

## 6. Limitations

- **Small dataset:** 3 synthetic scenarios, 39 facts and 30 questions. With both setups at 100%, a small loss in accuracy wouldn't show up.
- **Moderate history length:** about 40k characters per agent. Much longer histories were not tested.
- **No hard size limit:** for very long-lived agents, the summary itself can grow large.
- **The summary lags behind:** it runs in the background, so the latest requests may not be summarized yet.
- **The cut point is by entry count,** so a summary step can split a request.
- **Extra LLM call per 40 entries,** and a summary could drop or invent facts. Not observed here, but the sample is small.
- **Retention is measured by exact string match:** it checks that the value is present, not that it's correctly attributed.

## Future Improvements

- Bound the summary by re-summarizing it past a size limit, with a truncation cap as a safety net.
- Cut at request boundaries instead of a fixed entry count.
- Use a cheaper model for summarization, and test longer and real histories.

---
- **Raw outputs:** `results/20261209-162701/` (`metrics.json`, `runs.json`, `predictions.jsonl`, `llm_calls.json`, plus the `completed_runs.jsonl` checkpoint and `run_settings.json`). The earlier 1-scenario pilot is in `results/20261208-223642/`.
- **Re-print without LLM calls:** `python -m server.evals.summarization.evaluate --report server/evals/summarization/results/20261209-162701` (recomputes that folder's `metrics.json` in place).
