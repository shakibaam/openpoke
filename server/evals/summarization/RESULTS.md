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
- **Runs in the background,** per agent, with its own on/off setting, independent of the interaction agent's.
- **Clearing logs clears the summaries.**

**Why summarization:**
- **Truncation** (kept on a separate branch) was considered first: dropping old entries is cheap, but it loses old facts by design.
- **Summarization keeps them in compressed form,** and reuses code and a prompt pattern the project already has.
- **Covered by 10 functional tests,** including the background trigger, failure handling, agent isolation, history written before summarization was enabled, and turning summarization off and on again.

## 3. Evaluation Setup

**Dataset:**
- **3 synthetic scenarios.** Each is one long-lived agent with **30 requests × 8 log entries** (240 entries, about 40k characters of history) written in the real log format.
- **13 planted facts** and **10 questions** per scenario, of 6 types:

| Question type | Tests |
|---|---|
| old fact / recent fact | recall from the summarized part vs the raw part |
| temporal | the latest value, not an outdated one |
| task status | whether something is pending or done |
| multi-fact | combining two facts |
| unanswerable | answering "UNKNOWN" instead of guessing |

**Configurations:**
- **Baseline:** full history (original).
- **Proposed:** summarization with threshold 40 and tail 8.
- **Same setup for both:** the real execution-agent prompt, tools disabled, `anthropic/claude-sonnet-5.5`.

**Metrics:**
- **Effectiveness:** fact retention (the fact's value still appears in the prompt) and answer accuracy, scored by exact match after normalisation.
- **Efficiency:** history size, question input tokens and latency.
- **Cost:** question answering plus summarization.

**Run:** a pilot on **1 of the 3 scenarios** (`sarah_q3_report`).

## 4. Key Results

| | Baseline | Proposed | Change |
|---|---|---|---|
| **Effectiveness** | | | |
| Fact retention (13 facts) | 100% | 100% | – |
| Answer accuracy (10 questions) | 100% | 100% | – |
| **Efficiency** | | | |
| History size (characters) | 39,896 | 20,463 | **−48.7%** |
| Question input tokens (10 questions) | 185,977 | 96,387 | **−48.2%** |
| Question latency (mean) | 1.16 s | 0.79 s | −31.9% |
| **Cost** | | | |
| Question answering | $0.375 | $0.196 | −47.8% |
| Summarization (5 calls, background) | – | $0.201 | |
| **Total** | $0.375 | $0.397 | **+5.9%** |

**How the history changed over the 5 summarization steps:**

| After step | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Summary (characters) | 2.5k | 5.1k | 7.7k | 10.9k | 14.2k |
| Prompt history (characters) | 35.9k | 32.4k | 28.4k | 24.5k | 20.5k |

**Takeaways:**
1. **History and per-question cost roughly halved, with no measured loss.** All 10 older facts survived in the summary itself, and every question was answered correctly.
2. **Summarization isn't free.** In this pilot, its one-time cost ($0.20) outweighed the savings over 10 questions, so the total was 5.9% higher. Each question saved about $0.018, so the summary pays for itself after about 11 questions on the same history.
3. **The summary keeps growing,** by about 2.5–3.3k characters per step. Summarization slows history growth (roughly 2:1 on this data) but doesn't cap it.

## 5. Limitations and Trade-offs

- **Small pilot:** 1 of 3 scenarios, 10 questions and 13 facts. With both setups at 100%, a small loss in accuracy wouldn't show up.
- **No hard size limit:** for very long-lived agents, the summary itself can grow large.
- **The summary lags behind:** it runs in the background, so the most recent requests may not be summarized yet when the agent is called.
- **The cut point is by entry count,** so a summary step can split a request.
- **Extra cost and risk:** an extra LLM call per 40 entries, and the summary can drop or invent facts. This wasn't observed here, but the sample is small.
- **Retention is measured by exact string match:** it checks that the value is present, not that it's correctly attributed.

## 6. Future Improvements

- **Run the full evaluation:** all 3 scenarios, plus longer histories, to test the summary growth.
- **Bound the summary:** re-summarize the summary itself once it exceeds a size limit, or add a hard truncation cap as a safety net.
- **Cut at request boundaries** instead of a fixed entry count.
- **Use a cheaper or faster model for summarization** to cut the overhead.
- **Feed the summary into Problem 2's agent cards:** they already reuse it for retrieval.

---
- **Raw outputs:** `results/20261208-223642/` (`metrics.json`, `runs.json`, `predictions.jsonl`, `llm_calls.json`).
- **Tests:** `server/tests/test_history_summarization.py`.
- **Re-print without any LLM calls:** `python -m server.evals.summarization.evaluate --report results/20261208-223642`. This recomputes that folder's `metrics.json` in place.
