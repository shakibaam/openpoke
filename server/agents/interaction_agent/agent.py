"""Interaction agent helpers for prompt construction."""

from html import escape
from pathlib import Path
from typing import Dict, List

from ...config import get_settings
from ...services.execution import get_agent_roster
from ...services.execution.agent_cards import render_cards
from ...services.execution.agent_retrieval import select_agents

_prompt_path = Path(__file__).parent / "system_prompt.md"
SYSTEM_PROMPT = _prompt_path.read_text(encoding="utf-8").strip()
IMPROVED_SYSTEM_PROMPT = _prompt_path.with_name("system_prompt_improved.md").read_text(encoding="utf-8").strip()

# Extra rules for agent_retrieval="dense_threshold", which also lists archived agents. Inserted at the end of
# "Choosing an agent" in that mode only, so the improved prompt (and earlier evaluation results) are unchanged.
_ARCHIVED_AGENTS_RULES = """- `<active_agents>` here lists only agents similar to the current message, and may be empty. Each has `lifecycle="active"` or `lifecycle="archived"`. Archived agents were set aside because they were not used for a while; their history is kept.
- To continue the work of an archived agent, send to its exact `agent_name`: this reactivates it with all its history. Prefer this over creating a new agent for the same person, thread or task.
- When you create or reactivate an agent, the least recently used agents may be archived to make room; the tool result lists them in `archived_agents`. They can be reactivated the same way later."""
_CHOOSING_END = "\n\nSplitting and parallel work"
assert IMPROVED_SYSTEM_PROMPT.count(_CHOOSING_END) == 1
IMPROVED_SYSTEM_PROMPT_WITH_ARCHIVED = IMPROVED_SYSTEM_PROMPT.replace(
    _CHOOSING_END, "\n" + _ARCHIVED_AGENTS_RULES + _CHOOSING_END
)


# Load and return the pre-defined system prompt from markdown file
def build_system_prompt() -> str:
    """Return the static system prompt for the interaction agent."""
    settings = get_settings()
    if settings.delegation_prompt == "improved":
        if settings.agent_retrieval == "dense_threshold":
            return IMPROVED_SYSTEM_PROMPT_WITH_ARCHIVED
        return IMPROVED_SYSTEM_PROMPT
    return SYSTEM_PROMPT


# Build structured message with conversation history, active agents, and current turn
def prepare_message_with_history(
    latest_text: str,
    transcript: str,
    message_type: str = "user",
) -> List[Dict[str, str]]:
    """Compose a message that bundles history, roster, and the latest turn."""
    sections: List[str] = []

    sections.append(_render_conversation_history(transcript))
    sections.append(_render_active_agents_section(latest_text))
    sections.append(_render_current_turn(latest_text, message_type))

    content = "\n\n".join(sections)
    return [{"role": "user", "content": content}]


# Format conversation transcript into XML tags for LLM context
def _render_conversation_history(transcript: str) -> str:
    history = transcript.strip()
    if not history:
        history = "None"
    return f"<conversation_history>\n{history}\n</conversation_history>"


# Agent roster section: original names-only list, or the selected agents with short details
def _render_active_agents_section(latest_text: str) -> str:
    if get_settings().agent_retrieval == "off":
        return f"<active_agents>\n{_render_active_agents()}\n</active_agents>"

    from .tools import busy_agent_names  # lazy: tools imports the execution batch manager

    cards, total = select_agents(latest_text, busy_agent_names())
    show_lifecycle = get_settings().agent_retrieval == "dense_threshold"
    return f'<active_agents shown="{len(cards)}" total="{total}">\n{render_cards(cards, show_lifecycle)}\n</active_agents>'


# Format currently active execution agents into XML tags for LLM awareness
def _render_active_agents() -> str:
    roster = get_agent_roster()
    roster.load()
    agents = roster.get_agents()

    if not agents:
        return "None"

    rendered: List[str] = []
    for agent_name in agents:
        name = escape(agent_name or "agent", quote=True)
        rendered.append(f'<agent name="{name}" />')

    return "\n".join(rendered)


# Wrap the current message in appropriate XML tags based on sender type
def _render_current_turn(latest_text: str, message_type: str) -> str:
    tag = "new_agent_message" if message_type == "agent" else "new_user_message"
    body = latest_text.strip()
    return f"<{tag}>\n{body}\n</{tag}>"
