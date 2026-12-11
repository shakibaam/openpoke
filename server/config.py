"""Simplified configuration management."""

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


def _load_env_file() -> None:
    """Load .env from root directory if present."""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key, value = stripped.split("=", 1)
                key, value = key.strip(), value.strip().strip("'\"")
                if key and value and key not in os.environ:
                    os.environ[key] = value
    except Exception:
        pass


_load_env_file()


DEFAULT_APP_NAME = "OpenPoke Server"
DEFAULT_APP_VERSION = "0.3.0"
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"  # anthropic/claude-sonnet-4 is no longer on OpenRouter


def _env_int(name: str, fallback: int) -> int:
    try:
        return int(os.getenv(name, str(fallback)))
    except (TypeError, ValueError):
        return fallback


def _env_float(name: str, fallback: float) -> float:
    try:
        return float(os.getenv(name, str(fallback)))
    except (TypeError, ValueError):
        return fallback


class Settings(BaseModel):
    """Application settings with lightweight env fallbacks."""

    # App metadata
    app_name: str = Field(default=DEFAULT_APP_NAME)
    app_version: str = Field(default=DEFAULT_APP_VERSION)

    # Server runtime
    server_host: str = Field(default=os.getenv("OPENPOKE_HOST", "0.0.0.0"))
    server_port: int = Field(default=_env_int("OPENPOKE_PORT", 8001))

    # LLM model selection (overridable via env / .env)
    interaction_agent_model: str = Field(default=os.getenv("INTERACTION_AGENT_MODEL", DEFAULT_MODEL))
    execution_agent_model: str = Field(default=os.getenv("EXECUTION_AGENT_MODEL", DEFAULT_MODEL))
    execution_agent_search_model: str = Field(default=os.getenv("EXECUTION_AGENT_SEARCH_MODEL", DEFAULT_MODEL))
    summarizer_model: str = Field(default=os.getenv("SUMMARIZER_MODEL", DEFAULT_MODEL))
    email_classifier_model: str = Field(default=os.getenv("EMAIL_CLASSIFIER_MODEL", DEFAULT_MODEL))

    # Credentials / integrations
    openrouter_api_key: Optional[str] = Field(default=os.getenv("OPENROUTER_API_KEY"))
    composio_gmail_auth_config_id: Optional[str] = Field(default=os.getenv("COMPOSIO_GMAIL_AUTH_CONFIG_ID"))
    composio_api_key: Optional[str] = Field(default=os.getenv("COMPOSIO_API_KEY"))

    # HTTP behaviour
    cors_allow_origins_raw: str = Field(default=os.getenv("OPENPOKE_CORS_ALLOW_ORIGINS", "*"))
    enable_docs: bool = Field(default=os.getenv("OPENPOKE_ENABLE_DOCS", "1") != "0")
    docs_url: Optional[str] = Field(default=os.getenv("OPENPOKE_DOCS_URL", "/docs"))

    # Summarisation controls
    conversation_summary_threshold: int = Field(default=100)
    conversation_summary_tail_size: int = Field(default=10)
    # Execution history: summarize the oldest THRESHOLD entries once THRESHOLD + TAIL_SIZE are unsummarized
    execution_summary_threshold: int = Field(default=_env_int("EXECUTION_SUMMARY_THRESHOLD", 40))
    execution_summary_tail_size: int = Field(default=_env_int("EXECUTION_SUMMARY_TAIL_SIZE", 8))

    # Agent roster shown to the interaction agent
    # off = original names-only roster | all = every agent with details | bm25 / dense = top-k with details
    # dense_threshold = active AND archived agents with cosine >= threshold, top-k (may be empty)
    agent_retrieval: str = Field(default=os.getenv("AGENT_RETRIEVAL", "off"))
    agent_retrieval_top_k: int = Field(default=_env_int("AGENT_RETRIEVAL_TOP_K", 5))
    # Placeholder until calibrated offline (MiniLM cosine similarity)
    agent_retrieval_threshold: float = Field(default=_env_float("AGENT_RETRIEVAL_THRESHOLD", 0.3))
    # original = original interaction prompt | improved = clearer create/reuse/parallel rules
    delegation_prompt: str = Field(default=os.getenv("DELEGATION_PROMPT", "original"))
    # exact = original (names must match exactly) | slug = names that map to the same log file are one agent
    agent_name_matching: str = Field(default=os.getenv("AGENT_NAME_MATCHING", "exact"))
    # Most agents kept active (shown to routing); the least recently used are archived. 0 = unlimited
    max_active_agents: int = Field(default=_env_int("MAX_ACTIVE_AGENTS", 0))

    # 1 = Gmail is read-only: write tools are hidden from execution agents and blocked in the Gmail client
    gmail_read_only: bool = Field(default=os.getenv("GMAIL_READ_ONLY", "0") == "1")

    @property
    def cors_allow_origins(self) -> List[str]:
        """Parse CORS origins from comma-separated string."""
        if self.cors_allow_origins_raw.strip() in {"", "*"}:
            return ["*"]
        return [origin.strip() for origin in self.cors_allow_origins_raw.split(",") if origin.strip()]

    @property
    def resolved_docs_url(self) -> Optional[str]:
        """Return documentation URL when docs are enabled."""
        return (self.docs_url or "/docs") if self.enable_docs else None

    @property
    def summarization_enabled(self) -> bool:
        """Flag indicating conversation summarisation is active."""
        return self.conversation_summary_threshold > 0

    @property
    def execution_summarization_enabled(self) -> bool:
        """Flag indicating execution-agent summarisation is active (independent of the above)."""
        return self.execution_summary_threshold > 0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
