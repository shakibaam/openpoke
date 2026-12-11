# Roster name index: results

**Change.** `AgentRoster` keeps a name → entry dictionary next to its ordered list.
`get_status`, `get_description`, `is_archived`, `add_agent`, `archive` and `reactivate` now look up a name in O(1)
instead of scanning the roster. Building every card therefore costs O(N) instead of O(N²).

**Benchmark.** `benchmark.py --baseline linear-roster` runs the same synthetic data and requests as the card-caching
benchmark (hashing encoder, `dense_threshold` 0.25, top 5). Both configurations use the card cache and run in the
same process:

| Configuration | Roster lookups |
|---|---|
| A | the previous linear `get_status` / `get_description` |
| B | the index |

Full tables are in [tables.md](tables.md); the raw data is in `summary.json` and `requests.jsonl`.

## Median latency, ms (before → after)

| Agents × entries | Warm | Archived follow-up | Lifecycle + busy | 10% updated | Cold |
|---|---|---|---|---|---|
| 200 × 40 | 9.8 → 3.8 | 4.9 → 4.1 | 5.3 → 4.1 | 11.0 → 10.6 | 83 / 63 |
| 1,000 × 40 | 48.8 → 22.8 (2.1×) | 50.1 → 26.4 | 53.5 → 36.4 | 79 → 73 | 346 / 364 |
| 1,000 × 400 | 53.5 → 27.5 (1.9×) | 55.9 → 29.3 | 54.8 → 26.4 | 152 → 127 | 1,072 / 1,052 |
| 5,000 × 40 | 847 → 127 (6.7×) | 815 → 111 | 772 → 120 | 941 → 293 | 2,518 / 1,997 |
| 5,000 × 400 | 983 → 132 (7.5×) | 827 → 140 | 816 → 138 | 1,351 → 644 | 6,613 / 5,939 |

- **Up to 200 agents:** the differences are within noise.
- **Cold requests:** these are dominated by reading every file and embedding every agent. The index saves the same
  absolute time there as on warm requests (about 0.7 s at 5,000 agents).

## Correctness

A and B returned the same selected agents in the same order, the same `AgentCard`s and scores differing by 0, on all
456 requests.

## Memory

- **The index:** one dictionary that shares the names and entry objects with the list. It takes 36 KB at 1,000
  agents and 144 KB at 5,000 (`sys.getsizeof`).
- **Why `tracemalloc` shows no difference:** both configurations build the index, since A only swaps the two lookup
  methods.
