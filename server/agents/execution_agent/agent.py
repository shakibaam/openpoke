"""Execution Agent implementation."""

from html import escape
from pathlib import Path
from typing import List, Optional, Dict, Any

from ...services.execution import get_execution_agent_logs
from ...logging_config import logger

# Max characters of past history put into an agent's prompt (~7.5k tokens).
MAX_HISTORY_CHARS = 30_000


def _render_entry(tag: str, timestamp: str, payload: str, max_len: Optional[int] = None) -> str:
    """Render one log entry like load_transcript(); if max_len is set, shorten its text to fit."""
    text = escape(payload, quote=False)
    attrs = f' timestamp="{timestamp}"' if timestamp else ""
    line = f"<{tag}{attrs}>{text}</{tag}>"
    if max_len is None or len(line) <= max_len:
        return line

    longest_marker = f"… [truncated {len(text):,} chars]"
    room = max(max_len - (len(line) - len(text)) - len(longest_marker), 0)
    cut = text[:room]
    amp = cut.rfind("&")
    if amp != -1 and ";" not in cut[amp:]:  # don't split an escaped character like &amp;
        cut = cut[:amp]
    marker = f"… [truncated {len(text) - len(cut):,} chars]"
    return f"<{tag}{attrs}>{cut}{marker}</{tag}>"


def _group_by_request(entries: List[tuple]) -> List[List[tuple]]:
    """Split log entries into groups, each starting at an agent_request."""
    groups: List[List[tuple]] = []
    for entry in entries:
        if entry[0] == "agent_request" or not groups:
            groups.append([])
        groups[-1].append(entry)
    return groups


def _fit_group(group: List[tuple], max_chars: int) -> str:
    """Shorten every entry of one oversized group so the whole group fits in max_chars."""
    while True:
        per_entry = (max_chars - (len(group) - 1)) // len(group)
        text = "\n".join(_render_entry(*entry, max_len=per_entry) for entry in group)
        if len(text) <= max_chars or len(group) == 1:
            return text
        group = group[:1] + group[2:]  # too many entries to fit: drop the oldest after the request


def _recent_history(groups: List[List[tuple]], budget: int) -> str:
    """Keep the newest whole request groups that fit in `budget` characters."""
    rendered = ["\n".join(_render_entry(*entry) for entry in group) for group in groups]
    full = "\n".join(rendered)
    if len(full) <= budget:
        return full

    room = budget - len(f"[{len(groups)} older requests omitted]\n")  # reserve space for the note
    kept: List[str] = []
    used = 0
    for text in reversed(rendered):
        extra = len(text) + (1 if kept else 0)  # +1 for the newline between groups
        if used + extra > room:
            break
        kept.append(text)
        used += extra

    if not kept:  # the newest group alone is too big: keep it, shortened
        kept = [_fit_group(groups[-1], room)]

    omitted = len(groups) - len(kept)
    return f"[{omitted} older requests omitted]\n" + "\n".join(reversed(kept))


# Load system prompt template from file
_prompt_path = Path(__file__).parent / "system_prompt.md"
if _prompt_path.exists():
    SYSTEM_PROMPT_TEMPLATE = _prompt_path.read_text(encoding="utf-8").strip()
else:
    # Placeholder template - you'll replace this with actual instructions
    SYSTEM_PROMPT_TEMPLATE = """You are an execution agent responsible for completing specific tasks using available tools.

Agent Name: {agent_name}
Purpose: {agent_purpose}

Instructions:
[TO BE FILLED IN BY USER]

You have access to Gmail tools to help complete your tasks. When given instructions:
1. Analyze what needs to be done
2. Use the appropriate tools to complete the task
3. Provide clear status updates on your actions

Be thorough, accurate, and efficient in your execution."""


class ExecutionAgent:
    """Manages state and history for an execution agent."""

    # Initialize execution agent with name, conversation limits, and log store access
    def __init__(
        self,
        name: str,
        conversation_limit: Optional[int] = None
    ):
        """
        Initialize an execution agent.

        Args:
            name: Human-readable agent name (e.g., 'conversation with keith')
            conversation_limit: Optional limit on past conversations to include (None = all)
        """
        self.name = name
        self.conversation_limit = conversation_limit
        self._log_store = get_execution_agent_logs()

    # Generate system prompt template with agent name and purpose derived from name
    def build_system_prompt(self) -> str:
        """Build the system prompt for this agent."""
        agent_purpose = f"Handle tasks related to: {self.name}"

        return SYSTEM_PROMPT_TEMPLATE.format(
            agent_name=self.name,
            agent_purpose=agent_purpose
        )

    # Combine base system prompt with conversation history, applying conversation limits
    def build_system_prompt_with_history(self) -> str:
        """
        Build system prompt including agent history.

        Returns:
            System prompt with embedded history transcript
        """
        base_prompt = self.build_system_prompt()

        groups = _group_by_request(list(self._log_store.iter_entries(self.name)))
        if not groups:
            return base_prompt

        if self.conversation_limit and self.conversation_limit > 0:
            groups = groups[-self.conversation_limit:]

        history = _recent_history(groups, MAX_HISTORY_CHARS)
        return f"{base_prompt}\n\n# Execution History\n\n{history}"

    # Format current instruction as user message for LLM consumption
    def build_messages_for_llm(self, current_instruction: str) -> List[Dict[str, str]]:
        """
        Build message array for LLM call.

        Args:
            current_instruction: Current instruction from interaction agent

        Returns:
            List of messages in OpenRouter format
        """
        return [
            {"role": "user", "content": current_instruction}
        ]

    # Log the agent's final response to the execution log store
    def record_response(self, response: str) -> None:
        """Record agent's response to the log."""
        self._log_store.record_agent_response(self.name, response)

    # Log tool invocation and results with truncated content for readability
    def record_tool_execution(self, tool_name: str, arguments: str, result: str) -> None:
        """Record tool execution details."""
        self._log_store.record_action(self.name, f"Calling {tool_name} with: {arguments[:200]}")
        # Record the tool response
        self._log_store.record_tool_response(self.name, tool_name, result[:500])
