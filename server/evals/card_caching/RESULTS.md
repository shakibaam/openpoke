# AgentCard caching: results

The card cache makes retrieval **7–34× faster with unchanged agents** (warm requests, ≤1,000 agents) and returns
**identical results**. It adds about **2–3 KB of memory per agent**, and cold requests are no faster.

Configurations:
- **A:** the code before this change, with the embedding cache only.
- **B:** A plus the card history cache.

Data: synthetic agents, of which 20 are active and the rest archived, in `dense_threshold` mode (threshold 0.25,
top 5). The same requests ran against byte-identical data in A and B. No LLM calls were made. The methodology is in
[README.md](README.md); the full tables are in [results/offline/tables.md](results/offline/tables.md) and
[results/minilm/tables.md](results/minilm/tables.md).

## Correctness

| Run | Requests (A and B each) | Same selected agents and order | Same `AgentCard`s | Max score difference |
|---|---|---|---|---|
| Hashing encoder, 50–5,000 agents | 456 | all | all | 0 |
| MiniLM, 200–1,000 agents | 156 | all | all | 0 |

The target agent was among the selected agents in exactly the same requests in A and B, archived targets included.
The few misses (4 of 33 with 5,000 agents, 1 of 39 with MiniLM at 1,000 × 400) come from near-identical synthetic
agents. They are identical in A and B and have nothing to do with caching.

## Latency (median ms)

Offline run with the deterministic hashing encoder. P95 values are in the tables.

| Agents × entries | Logs | Cold A / B | Warm A → B | 1% updated A → B | 10% updated A → B | Archived follow-up A → B | Lifecycle + busy A → B |
|---|---|---|---|---|---|---|---|
| 50 × 40 | 1 MB | 18 / 17 | 13 → 1.1 (12×) | 14 → 1.5 | 14 → 2.7 | 14 → 1.1 | 14 → 1.2 |
| 200 × 40 | 4 MB | 65 / 63 | 52 → 5.0 (10×) | 57 → 5.6 | 55 → 11 | 58 → 5.5 | 54 → 5.9 |
| 200 × 400 | 20 MB | 216 / 203 | 188 → 6.1 (31×) | 188 → 8.0 | 192 → 25 | 183 → 6.0 | 179 → 6.1 |
| 1,000 × 40 | 19 MB | 420 / 450 | 344 → 50 (7×) | 329 → 53 | 308 → 81 | 304 → 50 | 302 → 51 |
| 1,000 × 400 | 98 MB | 974 / 984 | 901 → 54 (17×) | 888 → 65 | 918 → 150 | 914 → 55 | 914 → 55 |
| 5,000 × 40 | 96 MB | 2,382 / 2,997 | 2,279 → 911 (2.5×) | 2,088 → 939 | 2,226 → 1,167 | 2,329 → 947 | 2,317 → 947 |
| 5,000 × 400 | 492 MB | 6,819 / 7,948 | 6,834 → 1,028 (6.6×) | 6,023 → 1,079 | 5,704 → 1,612 | 5,719 → 1,060 | 6,744 → 1,222 |

With the real MiniLM model (run on Apple MPS), the warm, archived follow-up and lifecycle speed-ups are similar:

| Agents × entries | Cold A / B | Warm A → B | Archived follow-up A → B | 1% / 10% updated, B |
|---|---|---|---|---|
| 200 × 40 | 838 / 805 | 112 → 14 (8×) | 113 → 18 | 39 / 118 |
| 1,000 × 400 | 8,487 / 7,122 | 1,421 → 62 (23×) | 1,144 → 75 | 137 / 768 |

**Work per request in B:**
- **Warm, archived follow-up and lifecycle + busy:** 0 rebuilds, 0 `.log` reads, 0 `.memory` reads and 0 new
  embeddings (100% hit rate).
- **With x% of agents updated:** exactly x% of cards are rebuilt and re-embedded (hit rate 99%, 95%, 90%).
- **A:** reads every `.log` and `.memory` file on every request.
- **Embeddings:** the same counts in A and B, since the embedding cache is unchanged.

## Cold cache vs warm cache

- **Cold requests** cost the same in A and B: every card is read and every document embedded. B adds two `stat`
  calls and one path computation per agent, about 0.15 s in total at 5,000 agents.
- **Cold-request noise at 5,000 agents:** the 2,382 vs 2,997 ms and 6,819 vs 7,948 ms differences are noise. Run
  alternately in one process, cold A and cold B took 2.3–3.0 s each.
- **MiniLM:** a cold request is dominated by embedding all agents (5.5–8.5 s at 1,000 agents). In the app this
  happens on the first message after a server start or Clear, because neither cache is persisted.
- **Warm requests:** B no longer depends on log length (50 vs 54 ms for 40 vs 400 entries at 1,000 agents). A grows
  with the total log size.
- **Partial updates:** the cost grows with the number of changed agents. With MiniLM, re-embedding the changed agents
  dominates.

## Memory

Measured with `tracemalloc`. Extra memory retained by B, per agent:

| History | 50 agents | 200 agents | 1,000 agents | 5,000 agents |
|---|---|---|---|---|
| 40 entries, no summary | 1.7 KB | 1.7–1.8 KB | 1.7 KB (MiniLM run)* | 1.2 KB |
| 400 entries, with a 1,000-character summary | 2.7 KB | 2.7 KB | 2.7 KB | 2.8 KB |

\* In the offline run this value came out negative (−0.9 KB), a measurement artefact; the MiniLM run on the same
data gives 1.7 KB.

- **What the extra memory holds:** the cache keeps the last 5 requests, the first request, the last-used timestamp,
  the summary text and two file signatures per agent. That is about 14 MB at 5,000 agents.
- **Peak memory:** the warm-request peak is lower in B (for example 37 → 28 MB at 5,000 × 400) because files are no
  longer read into memory. The cold-request peak is about the same in B (up to 10% higher).

## Remaining bottlenecks

1. **Roster lookups grew with N² (pre-existing). Fixed afterwards.** At 5,000 agents, 75% of a warm B request went to
   `AgentRoster.get_description` and `get_status`, which scanned the whole roster once per card. A name index now
   makes them O(1): warm requests at 5,000 agents dropped from 0.85–0.98 s to about 0.13 s, with identical results.
   See [results/roster_index/RESULTS.md](results/roster_index/RESULTS.md). The tables above were measured before this
   fix.
2. **Per-agent work on every request.** B still builds every card and, for each agent:
   - computes the agent's document and its SHA-1 (the embedding cache key);
   - calls `stat` on 2 files;
   - scores the agent against the query.

   This is about 50 ms at 1,000 agents and around 0.2 s at 5,000 without the roster cost.
3. **Cold start.** Embeddings and cards are cached only in memory, so every server start or Clear re-reads and
   re-embeds every agent.
