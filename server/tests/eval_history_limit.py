"""Print how much history goes into an agent's prompt as past requests pile up.

Run from the repo root:  python -m server.tests.eval_history_limit
Nothing is sent to OpenRouter or Gmail; logs are written to a temp folder.
"""

import tempfile
from pathlib import Path

from server.agents.execution_agent.agent import ExecutionAgent
from server.services.execution import log_store
from server.tests.test_history_limit import AGENT, history_chars, write_fake_requests


def main():
    print(f"{'requests':>8}  {'history chars':>13}  {'est. tokens':>11}")
    for count in (10, 50, 100, 250):
        with tempfile.TemporaryDirectory() as tmp:
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(Path(tmp))
            write_fake_requests(count)
            chars = history_chars(ExecutionAgent(AGENT))
            print(f"{count:>8}  {chars:>13,}  {chars // 4:>11,}")  # ~4 characters per token


if __name__ == "__main__":
    main()
