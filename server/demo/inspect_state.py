"""Read-only view of the execution agents on disk, for the live demo. Changes nothing.

Run from the repository root, with the same settings as the backend:
    set -a; source server/demo/demo.env; set +a
    python -m server.demo.inspect_state agents                 # active and archived agents
    python -m server.demo.inspect_state cards "<message>"      # retrieval scores and the cards that would be shown
    python -m server.demo.inspect_state log "<agent name>"     # execution log, one line per entry
    python -m server.demo.inspect_state memory "<agent name>"  # working-memory summary
Add --full to `log` to print whole entries instead of the first 120 characters.
"""

import argparse
import logging
import os
import sys
import warnings

from ..config import get_settings
from ..services.execution.agent_cards import build_cards, render_cards
from ..services.execution.agent_retrieval import _dense_ranker, build_query
from ..services.execution.log_store import get_execution_agent_logs
from ..services.execution.roster import get_agent_roster
from ..services.execution.summarization import get_agent_working_memory


def _short(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _settings_line() -> str:
    s = get_settings()
    return (f"retrieval={s.agent_retrieval} threshold={s.agent_retrieval_threshold} top_k={s.agent_retrieval_top_k} "
            f"max_active={s.max_active_agents} summary={s.execution_summary_threshold}+{s.execution_summary_tail_size} "
            f"gmail_read_only={s.gmail_read_only}")


def _known_agent(name: str) -> str:
    roster = get_agent_roster()
    resolved = roster.resolve_name(name)
    if roster.get_status(resolved) is None:
        sys.exit(f"No agent named {name!r}. Run: python -m server.demo.inspect_state agents")
    return resolved


def show_agents() -> None:
    roster = get_agent_roster()
    names = roster.get_agents(include_archived=True)
    active = roster.get_agents()
    print(_settings_line())
    print(f"{len(active)} active, {len(names) - len(active)} archived\n")
    print(f"{'STATUS':<9} {'LAST USED':<20} {'ENTRIES':>7} {'SUMMARIZED':>10}  NAME — description")
    for name in names:
        entries = list(get_execution_agent_logs().iter_entries(name))
        state = get_agent_working_memory(name).load_summary_state()
        summarized = f"0-{state.last_index}" if state.summary_text.strip() else "-"
        last_used = (entries[-1][1] or "") if entries else ""
        print(f"{roster.get_status(name):<9} {last_used:<20} {len(entries):>7} {summarized:>10}  "
              f"{name} — {_short(roster.get_description(name), 70)}")


# Libraries the embedding model loads, whose INFO logs, notices and warnings clutter the demo output
_NOISY_LOGGERS = ["sentence_transformers", "transformers", "huggingface_hub", "torch",
                  "httpx", "httpx2", "httpcore", "urllib3", "filelock"]


def _quiet_model_loading() -> None:
    """Hide progress bars, INFO logs and warnings from loading the local embedding model.

    Display only: errors (logging level ERROR and above, and exceptions) still show, and retrieval is unchanged.
    Must run before sentence-transformers is imported, which happens on the first embedding."""
    os.environ.setdefault("TQDM_DISABLE", "1")                  # "Loading weights" progress bar
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module=r"(torch|transformers|sentence_transformers|huggingface_hub)(\..*)?$")
    try:
        import torch  # noqa: F401  # torch resets its "torch" logger level on import, so set it afterwards
    except ImportError:
        return  # no dense retrieval installed: nothing to quiet
    logging.getLogger("torch").setLevel(logging.ERROR)  # hides "Redirects are currently not supported in MacOs"


def show_cards(message: str) -> None:
    """Score every agent (active and archived) against the message, as dense_threshold retrieval does."""
    _quiet_model_loading()
    s = get_settings()
    cards = build_cards(get_agent_roster().get_agents(include_archived=True))
    if not cards:
        print("No agents yet: the interaction agent sees an empty list and creates a new agent.")
        return
    query = build_query(message)
    scores = _dense_ranker.scores(query, cards)
    order = sorted(range(len(cards)), key=lambda i: -scores[i])
    shown = [i for i in order if scores[i] >= s.agent_retrieval_threshold][: s.agent_retrieval_top_k]
    print(_settings_line())
    print(f"\n{'SCORE':>6}  {'SHOWN':<5}  {'STATUS':<9} NAME")
    for i in order:
        status = "archived" if cards[i].archived else "active"
        print(f"{scores[i]:>6.2f}  {'yes' if i in shown else 'no':<5}  {status:<9} {cards[i].name}")
    print(f"\nShown = score >= {s.agent_retrieval_threshold}, at most {s.agent_retrieval_top_k}. "
          "AgentCards as rendered in the prompt:\n")
    print(render_cards([cards[i] for i in shown], show_lifecycle=True) if shown else "(none: a new agent is expected)")


def show_log(name: str, full: bool) -> None:
    name = _known_agent(name)
    last_index = get_agent_working_memory(name).load_summary_state().last_index
    print(f"Execution log of {name!r} (S = already in the working-memory summary)\n")
    for index, (tag, timestamp, payload) in enumerate(get_execution_agent_logs().iter_entries(name)):
        mark = "S" if index <= last_index else " "
        text = payload if full else _short(payload)
        print(f"{mark} {index:>3}  {timestamp or '':<19}  {tag:<15} {text}")


def show_memory(name: str) -> None:
    name = _known_agent(name)
    state = get_agent_working_memory(name).load_summary_state()
    total = len(list(get_execution_agent_logs().iter_entries(name)))
    if not state.summary_text.strip():
        s = get_settings()
        print(f"{name!r}: no summary yet ({total} entries; summarization starts at "
              f"{s.execution_summary_threshold + s.execution_summary_tail_size} unsummarized entries)")
        return
    print(f"{name!r}: entries 0-{state.last_index} summarized, {total - state.last_index - 1} raw entries after it, "
          f"updated {state.updated_at}\n")
    print(state.summary_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["agents", "cards", "log", "memory"])
    parser.add_argument("argument", nargs="?", help="message (cards) or agent name (log, memory)")
    parser.add_argument("--full", action="store_true", help="log: print whole entries")
    args = parser.parse_args()
    if args.command != "agents" and not args.argument:
        parser.error(f"{args.command} needs a {'message' if args.command == 'cards' else 'agent name'}")
    if args.command == "agents":
        show_agents()
    elif args.command == "cards":
        show_cards(args.argument)
    elif args.command == "log":
        show_log(args.argument, args.full)
    else:
        show_memory(args.argument)


if __name__ == "__main__":
    main()
