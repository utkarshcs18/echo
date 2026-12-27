"""Public Memory class (add, search, history, why, forget)"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from echo.database import connect
from echo.extract import extract_facts, resolve_time_window
from echo.llm import LLMClient
from echo.models import ActionType, Event, Fact, FactStatus, SourceType
from echo.resolve import resolve_candidate
from echo.retrieve import Embedder, HashEmbedder, Reranker, RetrievedFact, fact_text, hybrid_search
from echo.safety import check_candidate
from echo.store import LedgerStore


def _parse_dt(value: datetime | str | None, default_now: bool = False) -> datetime | None:
    if value is None:
        return datetime.now(UTC) if default_now else None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class Memory:
    """Bitemporal long-term memory ledger for chat assistants."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.embedder: Embedder = embedder or HashEmbedder()
        self.reranker = reranker
        self.llm = llm
        self.conn = connect(path=path, embedding_dim=self.embedder.dim)
        self.store = LedgerStore(self.conn)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def add(
        self,
        user_id: str,
        text: str,
        at: datetime | str | None = None,
        role: SourceType | str = SourceType.USER,
        dedupe_key: str | None = None,
    ) -> list[Fact]:
        """Record an event, extract facts, run safety & resolution, and update the ledger."""
        if self.llm is None:
            raise ValueError("Memory.add() requires an llm client.")

        said_at = _parse_dt(at, default_now=True)
        assert said_at is not None
        recorded_at = said_at
        source_type = role if isinstance(role, SourceType) else SourceType(role)

        event, created = self.store.add_event(
            Event(
                user_id=user_id,
                role=source_type,
                text=text,
                said_at=said_at,
                dedupe_key=dedupe_key,
            )
        )
        if not created or event.id is None:
            return []

        candidates = extract_facts(text=text, llm=self.llm, said_at=said_at, role=source_type.value)
        affected_facts: list[Fact] = []

        for cand in candidates:
            safety = check_candidate(cand, message_text=text, source_type=source_type)
            if not safety.allowed:
                continue

            valid_from, valid_to = resolve_time_window(
                said_at=said_at,
                kind=cand.kind,
                time_phrase=cand.time_phrase,
            )
            existing = self.store.find_facts(
                user_id=user_id,
                subject=cand.subject,
                predicate=cand.predicate,
                statuses=[FactStatus.ACTIVE],
            )
            action = resolve_candidate(
                candidate=cand,
                existing=existing,
                source_type=source_type,
                quarantine=safety.quarantine,
            )

            if action.type == ActionType.ADD_SOURCE:
                for fid in action.target_fact_ids:
                    self.store.link_source(fid, event.id, cand.quote)
                    existing_fact = self.store.get_fact(fid)
                    if existing_fact is not None:
                        affected_facts.append(existing_fact)
                continue

            if action.type == ActionType.DELETE:
                for fid in action.target_fact_ids:
                    self.store.invalidate_fact(
                        fid, invalidated_at=recorded_at, status=FactStatus.SUPERSEDED
                    )
                continue

            if action.type == ActionType.CLOSE_OLD_ADD:
                for fid in action.target_fact_ids:
                    self.store.close_fact(fid, valid_to=valid_from, status=FactStatus.SUPERSEDED)
            elif action.type == ActionType.INVALIDATE_OLD_ADD:
                for fid in action.target_fact_ids:
                    self.store.invalidate_fact(
                        fid, invalidated_at=recorded_at, status=FactStatus.SUPERSEDED
                    )

            status = FactStatus.ACTIVE
            if action.type == ActionType.QUARANTINE:
                status = FactStatus.QUARANTINED
            elif action.type == ActionType.DISPUTE:
                status = FactStatus.DISPUTED

            new_fact = Fact(
                user_id=user_id,
                subject=cand.subject,
                predicate=cand.predicate,
                value=cand.value,
                valid_from=valid_from,
                valid_to=valid_to if action.type == ActionType.ADD_WITH_END else None,
                recorded_at=recorded_at,
                source_type=source_type,
                status=status,
            )
            emb = self.embedder.embed(fact_text(new_fact))
            saved = self.store.add_fact(new_fact, embedding=emb)
            if saved.id is not None:
                self.store.link_source(saved.id, event.id, cand.quote)
            affected_facts.append(saved)

        return affected_facts

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
        as_of: datetime | str | None = None,
        include_untrusted: bool = False,
    ) -> list[RetrievedFact]:
        
        """Hybrid search (FTS5 + vector + RRF) with optional point-in-time as_of filter."""
        as_of_dt = _parse_dt(as_of, default_now=False)
        return hybrid_search(
            store=self.store,
            embedder=self.embedder,
            user_id=user_id,
            query=query,
            limit=limit,
            as_of=as_of_dt,
            include_untrusted=include_untrusted,
            reranker=self.reranker,
        )

    def history(
        self,
        user_id: str,
        predicate: str | None = None,
        subject: str | None = None,
    ) -> list[Fact]:
        """Return chronological fact history (including superseded/expired facts)."""
        return self.store.find_facts(
            user_id=user_id,
            subject=subject,
            predicate=predicate,
        )

    def why(self, fact_id: int) -> dict[str, object] | None:
        """Trace a fact back to its source events and supporting quotes."""
        fact = self.store.get_fact(fact_id)
        if fact is None:
            return None
        sources = self.store.get_sources(fact_id)
        return {
            "fact": fact,
            "sources": [{"event": ev, "quote": quote} for ev, quote in sources],
        }

    def forget(self, user_id: str, fact_id: int | None = None) -> dict[str, int]:
        """Hard-delete a specific fact or all facts and events for a user."""
        if fact_id is not None:
            return self.store.delete_user_data(
                user_id=user_id,
                fact_ids=[fact_id],
                delete_events=False,
            )
        return self.store.delete_user_data(user_id=user_id, fact_ids=None, delete_events=True)
