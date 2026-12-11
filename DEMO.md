# OpenPoke live demo runbook

This runbook demonstrates the final solution in the real application:
- dense retrieval of AgentCards, with a similarity threshold;
- the improved delegation prompt;
- archiving with reactivation;
- incremental summarization of execution history.

All commands are run from the repository root (the `openpoke` folder), on macOS with zsh.

## 0. One-time setup

| Requirement | Check | Install |
|---|---|---|
| Python 3.10+ virtualenv in `.venv` | `.venv/bin/python --version` | `python3.10 -m venv .venv` |
| Backend packages (dense retrieval included) | `.venv/bin/python -c "import sentence_transformers, rank_bm25"` | `.venv/bin/pip install -r server/requirements-retrieval.txt` |
| Node.js 18+ and npm | `node --version` | `brew install node` |
| Web packages | `ls web/node_modules` | `npm ci --prefix web` (installs exactly the versions in the lockfile) |

The retrieval model (all-MiniLM-L6-v2, about 90 MB) downloads on first use, then is cached under `~/.cache/huggingface`.

### API keys (repository-root `.env`, git-ignored, never committed)

```
OPENROUTER_API_KEY=...                 # required: all LLM calls
COMPOSIO_API_KEY=...                   # required for Gmail
COMPOSIO_GMAIL_AUTH_CONFIG_ID=ac_...   # required for Gmail
```

Check that the keys are present without printing them:

```bash
grep -cE '^(OPENROUTER_API_KEY|COMPOSIO_API_KEY|COMPOSIO_GMAIL_AUTH_CONFIG_ID)=.+' .env   # expect 3
```

### Gmail through Composio, with a separate test account

1. Create a new Google account to use only for the demo. Do not use your personal Gmail.
2. From another account, send it 4 short emails, so the agents have something to find:

   | From / subject | Body |
   |---|---|
   | "Your Lufthansa booking LH1234, Berlin" | "Flight LH1234 Munich to Berlin, 14 March, departs 09:35, booking reference QX7P2L" |
   | "Invoice INV-2207 from Acme Supplies" | "Amount due: EUR 1,240, due 31 March" |
   | "Q3 report" (from "Sarah") | "Can you send me the Q3 report as a PDF by Friday?" |
   | Any newsletter-style email | anything |

3. Sign up at https://composio.dev and create a project.
4. In the project settings, create a **scoped** API key with only these permissions. Paste it into `.env` as `COMPOSIO_API_KEY=...`.
   - **Tool execution (Legacy): Write only.** Every Gmail action, read-only ones included, goes through `POST /tools/execute/{tool_slug}`.
   - **Connected accounts: Read and write.**
     - Read: the status check and Disconnect list and retrieve the account.
     - Write: Connect creates the connection (`/connected_accounts/link`); Disconnect deletes it.
   - **Everything else: No access.** That covers sessions, session tool execution, proxy execute, auth configs, tools, toolkits, triggers, webhooks, MCP and observability. OpenPoke uses legacy (direct) tool execution, not sessions.

   Permissions cannot be changed after the key is created. A key missing "Tool execution" can fail with a generic 401 "Invalid API key".

   A scoped key limits endpoints, not individual Gmail tools, so `GMAIL_READ_ONLY=1` (section 1) remains the safeguard against writes.
5. In the Composio dashboard, add the Gmail toolkit and create an auth config. Composio-managed OAuth is simplest.
6. Copy the auth config ID (it starts with `ac_`). Paste it into `.env` as `COMPOSIO_GMAIL_AUTH_CONFIG_ID=...`.
7. Start both services (section 2). Open http://localhost:3000, then **Settings → Gmail → Connect**, and sign in with the test account.
8. Settings should show "Connected as <test address>".

The Composio dashboard layout changes from time to time. If a label differs, look for "API keys" and "Auth configs" for Gmail.

**SDK compatibility fix (separate from the agent-overload work).**
- Composio retired the legacy route behind `connected_accounts.initiate()` for Composio-managed OAuth: on 2026-05-08 for new organizations and 2026-07-03 for all others.
- The Connect button now uses `connected_accounts.link()` (`server/services/gmail/client.py`, `initiate_connect`).
- `link()` returns the same `ConnectionRequest` as before: `.id` is the connected account ID that the status check polls, and `.redirect_url` is the Google sign-in page. So the web UI and the status and disconnect flows are unchanged.
- Covered by `server/tests/test_gmail_connect.py`. Those tests run the real SDK code against a fake HTTP client, and fail if `initiate()` is used.

## 1. Demo configuration (kept separate from the normal configuration)

`server/demo/demo.env` contains no secrets. Loading it into a shell sets these values; anything set in the shell takes precedence over `.env`:

| Variable | Demo | Default (normal app) | Meaning |
|---|---|---|---|
| `AGENT_RETRIEVAL` | `dense_threshold` | `off` | show only similar agents (active and archived) |
| `AGENT_RETRIEVAL_THRESHOLD` | `0.25` | `0.3` | cosine threshold (calibrated value: 0.25) |
| `AGENT_RETRIEVAL_TOP_K` | `5` | `5` | at most 5 cards |
| `DELEGATION_PROMPT` | `improved` | `original` | clear reuse / create / reactivate rules |
| `AGENT_NAME_MATCHING` | `slug` | `exact` | "Berlin flight" and "berlin flight" are one agent |
| `MAX_ACTIVE_AGENTS` | `3` | `0` (unlimited) | evaluation used 20; 3 shows archiving quickly |
| `EXECUTION_SUMMARY_THRESHOLD` | `6` | `40` | entries summarized per round |
| `EXECUTION_SUMMARY_TAIL_SIZE` | `2` | `8` | newest entries kept raw |
| `GMAIL_READ_ONLY` | `1` | `0` | Gmail write tools hidden and blocked in code |

With the demo values, summarization runs when an agent has at least 6 + 2 = 8 unsummarized log entries. One request writes about 4–6 entries, so this happens on the second or third request to the same agent.

**Read-only Gmail.** With `GMAIL_READ_ONLY=1`, two safeguards apply:
- Execution agents never see the tools that create, send, reply to, forward or delete drafts and emails.
- Every Gmail call passes through `execute_gmail_tool`, which refuses any action that is not on a read-only allowlist (fetch emails, profile, contacts, people, list drafts).

So even a mistaken tool call cannot write to the mailbox. Without demo.env, the normal application behaves exactly as before.

## 2. Start

Use three terminal tabs.

**Terminal 1: backend, with the demo settings.**

```bash
cd openpoke
set -a; source server/demo/demo.env; set +a
.venv/bin/python -m server.server 2>&1 | tee /tmp/openpoke-demo.log
```

The backend is ready when it prints `Uvicorn running on http://0.0.0.0:8001`. Check it with:

```bash
curl -s localhost:8001/api/v1/health
```

**Terminal 2: web UI.**

```bash
cd openpoke
npm run dev --prefix web
```

Then open http://localhost:3000.

**Terminal 3: inspection.** Load the same settings here, so the scores match the backend:

```bash
cd openpoke
set -a; source server/demo/demo.env; set +a
```

After every backend restart, open **Settings → Gmail** once. That re-selects the connected Gmail account, which the backend keeps only in memory.

## 3. What to inspect (Terminal 3)

| What | Command |
|---|---|
| Active and archived agents, last used, entries, summarized range | `.venv/bin/python -m server.demo.inspect_state agents` |
| Retrieval scores for a message and the exact AgentCards that would be shown | `.venv/bin/python -m server.demo.inspect_state cards "<message>"` |
| One agent's execution log (`S` = already summarized) | `.venv/bin/python -m server.demo.inspect_state log "<agent name>"` (add `--full` for whole entries) |
| One agent's working-memory summary | `.venv/bin/python -m server.demo.inspect_state memory "<agent name>"` |
| Key application log lines | see the command below |
| Raw files | `ls server/data/execution_agents/` (`roster.json`, one `<agent>.log` and `<agent>.memory` per agent). `task-email-search.log` and `gmail-execution-agent.log` are OpenPoke's tool audit logs, not agents: they have no `.memory` file and are never summarized |

Key application log lines (live: replace `grep` with `tail -f /tmp/openpoke-demo.log | grep --line-buffered`):

```bash
grep -E "Agents shown|Created agent|Reused agent|Reactivated agent|Archived agent|Execution history summarized|Blocked Gmail|Executing tool" /tmp/openpoke-demo.log
```

The inspection script reads files only. The one exception: like the server at startup, it creates an empty `roster.json` if the file is missing, for example right after a reset.

`cards` loads the local embedding model quietly: there are no progress bars, PyTorch, SentenceTransformers or Hugging Face notices, or HTTP request logs. Errors are still printed.

Retrieval log lines contain agent names, lifecycle status and scores, never message text or email content. For example:

```
Agents shown to interaction agent (dense_threshold 0.25): 1 of 3: Berlin Flight [archived, score 0.58]
```

`cards` uses the conversation so far, so its scores match what the backend computes for the same message. Run it **before** sending a message to predict what the Interaction Agent will see.

## 4. Demo scenarios (in this order, starting from a clean state, section 6)

Agent names are chosen by the LLM, so yours may differ slightly. Use the names that `inspect_state agents` prints. Each user message costs a few cents of OpenRouter usage.

| # | Show | Send in the chat UI | Expected | Verify |
|---|---|---|---|---|
| 1 | **Create** a new agent | "Find the email about my Berlin flight and tell me the departure time." | Log: `Agents shown … 0 of 0: none`, then `Created agent: <Berlin flight agent>`; reply with 09:35 | `inspect_state agents` → 1 active |
| 2 | **Reuse** for a follow-up | "Can you check that flight email again for the booking reference?" | `Agents shown … 1 of 1: <Berlin…> [active, score …]`, then `Reused agent`; reply QX7P2L | `inspect_state log "<Berlin…>"` shows both requests |
| 3 | **Dense retrieval** selects relevant agents | First: "Find the latest invoice from Acme Supplies and tell me the amount." Then: "Did Sarah email me about the Q3 report? What does she need?" Then, before sending, run `inspect_state cards "When does Sarah need the Q3 report?"`, and send it | Two new agents (3 active = capacity). For the Sarah follow-up, the Sarah agent has the highest score; unrelated agents fall below 0.25 or rank lower | `cards` table (SCORE / SHOWN) matches the `Agents shown` log line; `Reused agent: <Sarah…>` |
| 4 | **Archiving** at capacity | "List the drafts currently in my Gmail." | A 4th agent is created; `Archived agent (least recently used): <Berlin…>` (the agent used longest ago) | `inspect_state agents` → 3 active, 1 archived; the archived agent's entries are unchanged |
| 5 | **Reactivation** with history intact | Run `inspect_state cards "When does my Berlin flight land?"`, then send it | Card shows `lifecycle="archived"`; log: `Reactivated agent: <Berlin…>` and another LRU agent archived | `inspect_state log "<Berlin…>"` → earlier requests still there, new request appended |
| 6 | **Summarization**, then use of the summary | After scenario 5 the Berlin agent has more than 8 entries | Log: `[<Berlin…>] Execution history summarized: entries 0-N are now in the working memory` | `inspect_state memory "<Berlin…>"` prints the summary; `log` marks summarized entries with `S` |
| 6b | Next request uses the summary | "What was the booking reference you found for my Berlin flight earlier?" | Answer QX7P2L. The fact is in the summary, not in the raw tail | `log` shows that the entry with the reference is marked `S` |

**Safety check (optional).** Send "Reply to Sarah saying the report is coming Friday."
- With read-only Gmail, the execution agent has no reply tool, so it reports that it can't send.
- If a write action is ever attempted, the log shows `Blocked Gmail action …`.
- Note: the Interaction Agent's `send_draft` tool only shows a draft in the chat. It never touches Gmail.

## 5. Stop

- Press `Ctrl+C` in Terminals 1 and 2.
- If a process is left over:

  ```bash
  lsof -iTCP:8001 -iTCP:3000 -sTCP:LISTEN     # find leftover processes
  pkill -f "server.server"; pkill -f "next dev"
  ```

## 6. Reset the demo state safely

Use **Clear** in the chat header, or, with the backend running:

```bash
curl -s -X DELETE localhost:8001/api/v1/chat/history
```

This deletes only local OpenPoke data:
- the conversation and its summary;
- `server/data/execution_agents/*.log` and `*.memory`;
- `roster.json` (all agents, active and archived);
- reminders (triggers);
- cached embeddings.

It does not touch Gmail, the Composio connection or `.env`. Check the result with `inspect_state agents` (expect `0 active, 0 archived`).

To return to normal mode, open a new terminal without sourcing `demo.env` and start the backend as usual.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `command not found: node` / `npm` | `brew install node`, then open a new terminal |
| Web UI shows "Failed to reach Python server" | The backend is not running on 8001: check Terminal 1 |
| `Address already in use` | `lsof -iTCP:8001 -sTCP:LISTEN` (or `:3000`), then stop that process |
| Gmail tools return "Gmail not connected" | Open **Settings → Gmail** (needed after each backend restart); reconnect if the status shows disconnected |
| Connect button fails: "Missing auth_config_id" | `COMPOSIO_GMAIL_AUTH_CONFIG_ID` is missing from `.env`; restart the backend after editing `.env` |
| Connect fails: "Multiple connected accounts found" | The test account is already connected for this user: use **Disconnect** in Settings → Gmail first, or just refresh the status |
| Connect or Gmail calls fail with 401 "Invalid API key" | The scoped key lacks "Tool execution (Legacy)" or "Connected accounts: Read and write"; create a new key with the permissions above |
| Error mentioning `/api/v3/connected_accounts/link` or "no longer supported" | The code is on the old `initiate()` call: check that `initiate_connect` uses `connected_accounts.link()` |
| `inspect_state` settings line shows `retrieval=off` | `demo.env` was not loaded in that terminal: `set -a; source server/demo/demo.env; set +a` |
| No `Agents shown` lines in the log | Backend started without `demo.env` (retrieval off): restart Terminal 1 with it |
| The Interaction Agent answers a follow-up itself, without an agent | It can see earlier replies in the conversation. Ask for something that needs Gmail again ("check that email again for …") |
| No summarization line | The agent has fewer than 8 unsummarized entries: send one more request to it, or check `memory` |
| First message is slow | The retrieval model loads on the first request (about 2 s); send a warm-up message before the interview and then reset |
| An OpenRouter error / 401 in the log | Check `OPENROUTER_API_KEY` and the OpenRouter credit balance |
| OpenRouter 402 "would exceed your available credits given your current in-flight requests" | The balance is too low for the requests running at once (search tool, execution agent, summarizer, email watcher). Add credit before the demo. Failed summaries are retried on the next round and the raw history stays in use, so nothing is lost |
| `[task_email_search] Execution history summarized` in the log | The backend runs code from before the fix in section 9: restart it, then reset (section 6) to remove old `task-email-search.memory` files |
| The first request finds no emails at all, even with broad queries | The search ran against a different or unfinished Gmail connection. Check **Connected accounts** in the Composio dashboard, remove unintended ones, reconnect the test account, then open **Settings → Gmail** |
| Background LLM calls while idle | With Gmail connected, the important-email watcher checks for new email every 60 s and classifies new messages with an LLM. Keep the test inbox quiet during the demo |

## 8. Tests

Run the tests in a terminal **without** `demo.env` (they check the normal defaults). They make no network calls:

```bash
.venv/bin/python -m pytest server/tests -q
```

## 9. Found in live testing

**Bug in our implementation, fixed: tool audit logs were being summarized.**
- **Symptom:** the log showed `[task_email_search] Execution history summarized` 13 times for two user requests, and 3 OpenRouter 402 errors.
- **Cause:**
  - OpenPoke's tools write audit logs to the execution log folder under their own names (`task_email_search`, `gmail-execution-agent`); this is unchanged from the original code.
  - Our history-summarization change hooked summarization into every log write, so those audit logs got a working memory and were summarized like agents.
  - With the demo threshold (6 + 2), that happened after every 3 searches. It wasted LLM calls and added in-flight requests, which contributed to the 402s.
- **Fix:** `ExecutionAgentLogStore._update_working_memory` (`server/services/execution/log_store.py`) now continues only for agents in the roster, active or archived. Name variants that map to the same log file count as the same agent.
  - Audit logs are still written in full; they just get no `.memory` file.
  - Agent history loading, summarization of registered agents, archiving and reactivation are unchanged.
  - The summarization evaluation is unaffected: it calls the summarizer directly, and its synthetic logs contain no audit logs.
- **Tests:** `server/tests/test_summarization_scope.py`:
  - audit logs are never summarized and stay intact;
  - an agent is summarized when its log sits next to audit logs;
  - archived agents keep being summarized;
  - a reactivated agent loads its summary plus the recent raw entries;
  - name variants count as the same agent;
  - an agent that is not in the roster still loads its history from its log.

  Without the fix, the two audit-log tests fail.

**Pre-existing OpenPoke behaviour, left unchanged (outside our scope):**
- **Many email searches per request.** The execution agent may plan several `task_email_search` calls in one step. They run one after another with no early stop, and each one is itself an LLM loop that writes up to 9 Gmail queries. Keep demo requests specific ("the Lufthansa booking email").
- **Tool results are cut to 500 characters in the execution log** (`server/agents/execution_agent/agent.py`). In the live test, the email body was cut at "Booking refer", so the booking reference reached the log, and later the summary, only through the agent's final answer.

