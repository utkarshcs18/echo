"""RRF hybrid search, time filters, reranker"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from echo.models import Event, Fact, FactStatus
from echo.store import LedgerStore


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic, zero-dependency token-hashing embedder for local/offline use."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class SentenceTransformerEmbedder:
    """Lazy-loaded sentence-transformers embedder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)

    def embed(self, text: str) -> list[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return [float(x) for x in vec.tolist()]


@dataclass
class RetrievedFact:
    """A retrieved fact with its relevance score and provenance sources."""

    fact: Fact
    score: float
    sources: list[tuple[Event, str]]


class Reranker(Protocol):
    """Optional post-RRF reranker."""

    def rerank(self, query: str, items: list[RetrievedFact]) -> list[RetrievedFact]: ...


def _is_valid_at(fact: Fact, at: datetime) -> bool:
    if fact.valid_from > at:
        return False
    if fact.valid_to is not None and fact.valid_to <= at:
        return False
    return not (fact.invalidated_at is not None and fact.invalidated_at <= at)


def fact_text(fact: Fact) -> str:
    """Render a fact into indexable text for embeddings and search."""
    return f"{fact.subject} {fact.predicate.replace('_', ' ')} {fact.value}"


def hybrid_search(
    store: LedgerStore,
    embedder: Embedder,
    user_id: str,
    query: str,
    limit: int = 5,
    as_of: datetime | None = None,
    include_untrusted: bool = False,
    reranker: Reranker | None = None,
    rrf_k: int = 60,
) -> list[RetrievedFact]:
    """Run FTS5 + vector KNN search fused with RRF, filtered by time and status."""
    candidate_limit = max(limit * 5, 25)
    fts_hits = store.search_fts(user_id=user_id, query=query, limit=candidate_limit)
    vec_hits = store.search_vec(embedding=embedder.embed(query), limit=candidate_limit)

    scores: dict[int, float] = {}
    for rank, (fact_id, _) in enumerate(fts_hits, start=1):
        scores[fact_id] = scores.get(fact_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (fact_id, _) in enumerate(vec_hits, start=1):
        scores[fact_id] = scores.get(fact_id, 0.0) + 1.0 / (rrf_k + rank)

    now = datetime.now(UTC)
    check_time = as_of if as_of is not None else now
    if check_time.tzinfo is None:
        check_time = check_time.replace(tzinfo=UTC)
    else:
        check_time = check_time.astimezone(UTC)

    results: list[RetrievedFact] = []
    for fact_id, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        fact = store.get_fact(fact_id)
        if fact is None or fact.user_id != user_id:
            continue
        if not include_untrusted and fact.status in {
            FactStatus.QUARANTINED,
            FactStatus.DISPUTED,
        }:
            continue
        if as_of is None:
            allowed_statuses = {FactStatus.ACTIVE}
            if include_untrusted:
                allowed_statuses.update({FactStatus.QUARANTINED, FactStatus.DISPUTED})
            if fact.status not in allowed_statuses:
                continue
            if fact.valid_to is not None and fact.valid_to <= check_time:
                continue
        else:
            if not _is_valid_at(fact, check_time):
                continue

        sources = store.get_sources(fact_id)
        results.append(RetrievedFact(fact=fact, score=score, sources=sources))

    if reranker is not None and results:
        results = reranker.rerank(query, results)

    return results[:limit]
