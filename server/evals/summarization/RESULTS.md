# Problem 1: Unbounded execution-agent history

Full metrics and details: [DETAILED_RESULTS.md](DETAILED_RESULTS.md).

## 1. Problem

Every LLM call by an execution agent puts the agent's **entire execution log** into the prompt: every request, tool call, tool result and response, forever. Cost and latency grow with every call, the agent eventually hits the context limit, and old tool output adds noise.

## 2. Proposed solution

**Reuse OpenPoke's existing conversation-summarization mechanism, per execution agent.**
- Once **40** new entries have built up beyond the **8** most recent, the oldest 40 are folded into the agent's summary, together with the previous summary.
- The prompt gets the summary, then the raw entries after the last summarized one.
- The original log stays complete; summarization runs in the background, per agent.

## 3. Evaluation

**Setup:** 3 synthetic agents, each with 240 log entries (30 requests) and 13 planted facts; 30 questions in total. Both configurations get the same history and questions; `anthropic/claude-sonnet-5.5` answers (tools disabled) and summarizes.

![Summarization evaluation methodology](results/20261209-162701/methodology_overview.svg)

| Metric | Baseline (full history) | Proposed (summarization) |
|---|---|---|
| **Fact preservation** (39 facts) | 100% | **100%** |
| **Question-answering accuracy** (30 questions) | 100% | **100%** |
| **History size** in the prompt (mean characters) | 39,799 | **17,964 (−54.9%)** |
| **Input tokens per question** (mean) | 18,547 | **8,688 (−53.2%)** |
| **Total LLM cost**, incl. summarization | $1.12 | **$1.06 (−5.2%)** |

**Main findings:** summarization more than halved the history in the prompt with no measured loss: all 30 older facts survived inside the summary, and every question was answered correctly, including the 3 unanswerable ones ("UNKNOWN", no hallucination). Even after paying for 15 summarization calls, the total cost was slightly lower.

## 4. Limitations

- **Small dataset:** 3 synthetic agents, 39 facts and 30 questions; with both at 100%, a small loss wouldn't show up.
- **Moderate history length:** about 40k characters per agent; much longer histories were not tested.
- **The summary keeps growing** (to 11.7k characters on average): summarization slows history growth but doesn't cap it.

More limitations, results by question type, per-step sizes and reproduction commands are in [DETAILED_RESULTS.md](DETAILED_RESULTS.md).
