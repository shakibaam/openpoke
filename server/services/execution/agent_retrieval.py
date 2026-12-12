"""Pick the execution agents shown to the interaction agent: all of them, or the top-k by BM25 or dense similarity.

dense_threshold also searches archived agents and keeps only those similar enough to the request, so the
interaction agent can reuse an active agent, reactivate an archived one, or create a new one.

Archived agents are searched without keeping their cards in memory: each keeps its embedding plus a small
record (file signatures, roster description, document hash). While those are unchanged, the cached
embedding is used as is; otherwise the card is read from disk and re-embedded if its document changed.
Only archived agents that are selected get a card built, for the prompt.

The interaction agent still makes the routing decision; retrieval only decides which candidates it sees.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from ...config import get_settings
from ...logging_config import logger
from ..conversation import get_conversation_log
from .agent_cards import (AgentCard, agent_document, build_cards, cached_card, clear_card_cache,
                          history_signatures, read_archived_card)
from .roster import get_agent_roster

CONTEXT_MESSAGES = 5
DENSE_MODEL = "all-MiniLM-L6-v2"


def build_query(latest_text: str) -> str:
    """Current message first, then the last 5 conversation messages, newest first.

    Order matters for the dense model, which truncates long input: old context is cut, not the request."""
    entries = [payload for tag, _, payload in get_conversation_log().iter_entries() if tag != "wait"]
    if entries and entries[-1].strip() == latest_text.strip():
        entries = entries[:-1]  # the runtime records the current message before building the prompt
    context = list(reversed(entries[-CONTEXT_MESSAGES:]))
    return "\n".join([latest_text.strip(), *context])


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rank_bm25(query: str, cards: List[AgentCard], k: int) -> List[AgentCard]:
    index = BM25Okapi([_tokens(agent_document(card)) or [""] for card in cards])
    scores = index.get_scores(_tokens(query))
    order = sorted(range(len(cards)), key=lambda i: -scores[i])  # stable: ties keep roster order
    return [cards[i] for i in order[:k]]


class DenseRanker:
    """Cosine similarity between the query and each agent document; embeddings cached per agent."""

    def __init__(self, encode: Optional[Callable[[List[str]], np.ndarray]] = None) -> None:
        self._encode = encode
        self._cache: Dict[str, Tuple[str, np.ndarray]] = {}  # agent name -> (document hash, vector)

    def _encoder(self) -> Callable[[List[str]], np.ndarray]:
        if self._encode is None:
            from sentence_transformers import SentenceTransformer  # optional dependency, loaded once

            model = SentenceTransformer(DENSE_MODEL)
            self._encode = lambda texts: model.encode(texts, show_progress_bar=False)
        return self._encode

    def _embed(self, texts: List[str]) -> np.ndarray:
        vectors = np.asarray(self._encoder()(texts), dtype=float)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def _agent_vectors(self, cards: List[AgentCard]) -> np.ndarray:
        documents = [agent_document(card) for card in cards]
        hashes = [_document_hash(doc) for doc in documents]
        stale = [i for i, card in enumerate(cards) if self._cache.get(card.name, ("",))[0] != hashes[i]]
        if stale:
            for i, vector in zip(stale, self._embed([documents[i] for i in stale])):
                self._cache[cards[i].name] = (hashes[i], vector)
        return np.stack([self._cache[card.name][1] for card in cards])

    def scores(self, query: str, cards: List[AgentCard]) -> np.ndarray:
        """Cosine similarity of each card to the query (unit vectors: dot product = cosine)."""
        return self._agent_vectors(cards) @ self._embed([query])[0]

    def rank(self, query: str, cards: List[AgentCard], k: int, threshold: Optional[float] = None) -> List[AgentCard]:
        """Top-k cards by cosine similarity; with a threshold, only cards scoring at least that."""
        return [card for card, _ in self.rank_with_scores(query, cards, k, threshold)]

    def rank_with_scores(self, query: str, cards: List[AgentCard], k: int,
                         threshold: Optional[float] = None) -> List[Tuple[AgentCard, float]]:
        """Same as rank, with each card's cosine similarity."""
        if not cards:
            return []
        scores = self.scores(query, cards)
        order = sorted(range(len(cards)), key=lambda i: -scores[i])  # stable: ties keep roster order
        if threshold is not None:
            order = [i for i in order if scores[i] >= threshold]
        return [(cards[i], float(scores[i])) for i in order[:k]]

    def cached_vector(self, name: str, document_hash: str) -> Optional[np.ndarray]:
        """The cached embedding if it was computed for exactly this document, else None."""
        entry = self._cache.get(name)
        return entry[1] if entry is not None and entry[0] == document_hash else None

    def clear(self) -> None:
        self._cache.clear()


def _document_hash(document: str) -> str:
    return hashlib.sha1(document.encode("utf-8")).hexdigest()


_dense_ranker = DenseRanker()

# Archived agent -> (file signatures, roster description, document hash) when its embedding was last checked.
_archived_records: Dict[str, Tuple[tuple, str, str]] = {}


def clear_retrieval_cache() -> None:
    """Drop cached embeddings, cached card history and archived-agent records (used by Clear)."""
    _dense_ranker.clear()
    clear_card_cache()
    _archived_records.clear()


def _log_selection(mode: str, ranked: List[Tuple[AgentCard, Optional[float]]], total: int) -> None:
    """One log line: the agents shown to the interaction agent, with lifecycle status and score.
    Only agent names are logged, never the message, requests or summaries."""
    shown = "; ".join(
        f"{card.name} [{'archived' if card.archived else 'active'}"
        f"{'' if score is None else f', score {score:.2f}'}]"
        for card, score in ranked
    )
    logger.info(f"Agents shown to interaction agent ({mode}): {len(ranked)} of {total}: {shown or 'none'}")


def select_agents(latest_text: str, busy_names: Set[str] = frozenset()) -> Tuple[List[AgentCard], int]:
    """Return (cards to show, total number of agents) according to settings.agent_retrieval."""
    settings = get_settings()
    k = settings.agent_retrieval_top_k
    if settings.agent_retrieval == "dense_threshold":
        return _select_above_threshold(latest_text, busy_names, k, settings.agent_retrieval_threshold)

    cards = build_cards(get_agent_roster().get_agents(), busy_names)
    if settings.agent_retrieval == "all" or len(cards) <= k:
        _log_selection(settings.agent_retrieval, [(card, None) for card in cards], len(cards))
        return cards, len(cards)

    query = build_query(latest_text)
    if settings.agent_retrieval == "dense":
        try:
            ranked = _dense_ranker.rank_with_scores(query, cards, k)
            _log_selection("dense", ranked, len(cards))
            return [card for card, _ in ranked], len(cards)
        except ImportError:
            logger.warning("sentence-transformers is not installed; falling back to BM25 agent retrieval")
    selected = rank_bm25(query, cards, k)
    _log_selection("bm25", [(card, None) for card in selected], len(cards))
    return selected, len(cards)


def remember_archived_agent(name: str) -> None:
    """Called on archive, before the agent's history is offloaded: record what its kept embedding was
    computed from, so retrieval can use the embedding without reading the agent's files again.
    Nothing is recorded unless the cached history still matches the files and the embedding matches it."""
    cached = cached_card(name)
    if cached is None:
        return
    signatures, card = cached
    if signatures != history_signatures(name):
        return
    document_hash = _document_hash(agent_document(card))
    if _dense_ranker.cached_vector(name, document_hash) is not None:
        _archived_records[name] = (signatures, get_agent_roster().get_description(name), document_hash)


def _archived_vector(name: str) -> Optional[np.ndarray]:
    """The archived agent's embedding, if its files, description and document are unchanged since it was checked."""
    record = _archived_records.get(name)
    if record is None:
        return None
    signatures, description, document_hash = record
    if signatures != history_signatures(name) or description != get_agent_roster().get_description(name):
        return None
    return _dense_ranker.cached_vector(name, document_hash)


def _select_above_threshold(latest_text: str, busy_names: Set[str], k: int, threshold: float) -> Tuple[List[AgentCard], int]:
    """Active and archived agents with cosine >= threshold, best first, at most k. Applied even when
    there are fewer than k agents, so the list can be empty: then no existing agent is a good match.

    Same ranking as scoring every card: one vector per agent in roster order, ties keep roster order."""
    roster = get_agent_roster()
    names = roster.get_agents(include_archived=True)
    query = build_query(latest_text)
    cards: Dict[str, AgentCard] = {}
    vectors: Dict[str, np.ndarray] = {}
    pending_records = {}
    active_cards = iter(build_cards([name for name in names if not roster.is_archived(name)], busy_names))
    for name in names:
        if roster.is_archived(name):
            vector = _archived_vector(name)
            if vector is not None:
                vectors[name] = vector
                continue
            description = roster.get_description(name)
            signatures, cards[name] = read_archived_card(name, busy_names)
            pending_records[name] = (signatures, description)
        else:
            _archived_records.pop(name, None)
            cards[name] = next(active_cards)
    try:
        built = list(cards.values())
        if built:
            vectors.update(zip(cards, _dense_ranker._agent_vectors(built)))
        for name, (signatures, description) in pending_records.items():
            _archived_records[name] = (signatures, description, _document_hash(agent_document(cards[name])))
        ranked = []
        if names:
            scores = np.stack([vectors[name] for name in names]) @ _dense_ranker._embed([query])[0]
            order = sorted(range(len(names)), key=lambda i: -scores[i])
            for i in [i for i in order if scores[i] >= threshold][:k]:
                card = cards.get(names[i]) or read_archived_card(names[i], busy_names)[1]
                ranked.append((card, float(scores[i])))
        _log_selection(f"dense_threshold {threshold:.2f}", ranked, len(names))
        return [card for card, _ in ranked], len(names)
    except ImportError:
        logger.warning("sentence-transformers is not installed; falling back to BM25 top-k without a threshold")
        all_cards = [cards.get(name) or read_archived_card(name, busy_names)[1] for name in names]
        selected = rank_bm25(query, all_cards, k) if all_cards else []
        _log_selection("bm25 fallback", [(card, None) for card in selected], len(names))
        return selected, len(names)
