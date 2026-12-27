"""All SQLite, FTS5, and vector SQL."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime

import sqlite_vec

from echo.models import Event, Fact, FactStatus, SourceType


def to_utc_iso(dt: datetime) -> str:
    """Normalize a datetime to a sortable UTC ISO-8601 string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.isoformat()


def from_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _fts_content(subject: str, predicate: str, value: str) -> str:
    pred_words = predicate.replace("_", " ")
    return f"{subject} {pred_words} {value}".strip()


def _safe_fts_query(query: str) -> str | None:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return None
    return " OR ".join(f'"{tok}"' for tok in tokens)


class LedgerStore:
    """Persistence layer for events, bitemporal facts, provenance, FTS5, and vectors."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def _row_to_event(self, row: sqlite3.Row) -> Event:
        return Event(
            id=row["id"],
            user_id=row["user_id"],
            role=SourceType(row["role"]),
            text=row["text"],
            said_at=from_iso(row["said_at"]),
            dedupe_key=row["dedupe_key"],
        )

    def _row_to_fact(self, row: sqlite3.Row) -> Fact:
        return Fact(
            id=row["id"],
            user_id=row["user_id"],
            subject=row["subject"],
            predicate=row["predicate"],
            value=row["value"],
            valid_from=from_iso(row["valid_from"]),
            valid_to=from_iso(row["valid_to"]) if row["valid_to"] else None,
            recorded_at=from_iso(row["recorded_at"]),
            invalidated_at=from_iso(row["invalidated_at"]) if row["invalidated_at"] else None,
            source_type=SourceType(row["source_type"]),
            status=FactStatus(row["status"]),
        )

    def add_event(self, event: Event) -> tuple[Event, bool]:
        """Insert an event idempotently by (user_id, dedupe_key). Returns (event, created)."""
        if event.dedupe_key is not None:
            existing = self.conn.execute(
                "SELECT * FROM events WHERE user_id = ? AND dedupe_key = ?",
                (event.user_id, event.dedupe_key),
            ).fetchone()
            if existing is not None:
                return self._row_to_event(existing), False

        cur = self.conn.execute(
            """
            INSERT INTO events (user_id, role, text, said_at, dedupe_key)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event.user_id,
                event.role.value,
                event.text,
                to_utc_iso(event.said_at),
                event.dedupe_key,
            ),
        )
        self.conn.commit()
        return event.model_copy(update={"id": cur.lastrowid}), True

    def get_event(self, event_id: int) -> Event | None:
        row = self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row is not None else None

    def add_fact(self, fact: Fact, embedding: list[float] | None = None) -> Fact:
        """Insert a fact and index it in FTS5 (and vec0 if an embedding is provided)."""
        cur = self.conn.execute(
            """
            INSERT INTO facts (
                user_id, subject, predicate, value,
                valid_from, valid_to, recorded_at, invalidated_at,
                source_type, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fact.user_id,
                fact.subject,
                fact.predicate,
                fact.value,
                to_utc_iso(fact.valid_from),
                to_utc_iso(fact.valid_to) if fact.valid_to else None,
                to_utc_iso(fact.recorded_at),
                to_utc_iso(fact.invalidated_at) if fact.invalidated_at else None,
                fact.source_type.value,
                fact.status.value,
            ),
        )
        fact_id = int(cur.lastrowid)

        self.conn.execute(
            "INSERT INTO facts_fts (fact_id, user_id, content) VALUES (?, ?, ?)",
            (fact_id, fact.user_id, _fts_content(fact.subject, fact.predicate, fact.value)),
        )

        if embedding is not None:
            self.conn.execute(
                "INSERT INTO facts_vec (fact_id, embedding) VALUES (?, ?)",
                (fact_id, sqlite_vec.serialize_float32(embedding)),
            )

        self.conn.commit()
        return fact.model_copy(update={"id": fact_id})

    def update_fact_embedding(self, fact_id: int, embedding: list[float]) -> None:
        self.conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
        self.conn.execute(
            "INSERT INTO facts_vec (fact_id, embedding) VALUES (?, ?)",
            (fact_id, sqlite_vec.serialize_float32(embedding)),
        )
        self.conn.commit()

    def link_source(self, fact_id: int, event_id: int, quote: str) -> None:
        """Record provenance linking a fact to a supporting event and quote."""
        self.conn.execute(
            """
            INSERT OR IGNORE INTO fact_sources (fact_id, event_id, quote)
            VALUES (?, ?, ?)
            """,
            (fact_id, event_id, quote),
        )
        self.conn.commit()

    def get_fact(self, fact_id: int) -> Fact | None:
        row = self.conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        return self._row_to_fact(row) if row is not None else None

    def find_facts(
        self,
        user_id: str,
        subject: str | None = None,
        predicate: str | None = None,
        statuses: Sequence[FactStatus] | None = None,
        as_of: datetime | None = None,
    ) -> list[Fact]:
        """Query facts for a user with optional subject, predicate, status, and as_of filters."""
        clauses = ["user_id = ?"]
        params: list[object] = [user_id]

        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        if statuses is not None:
            if not statuses:
                return []
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(s.value for s in statuses)
        if as_of is not None:
            iso = to_utc_iso(as_of)
            clauses.append("valid_from <= ?")
            params.append(iso)
            clauses.append("(valid_to IS NULL OR valid_to > ?)")
            params.append(iso)
            clauses.append("(invalidated_at IS NULL OR invalidated_at > ?)")
            params.append(iso)

        sql = f"SELECT * FROM facts WHERE {' AND '.join(clauses)} ORDER BY valid_from ASC, id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def close_fact(
        self,
        fact_id: int,
        valid_to: datetime,
        status: FactStatus = FactStatus.SUPERSEDED,
    ) -> None:
        """Close a fact's validity window without erasing its history."""
        self.conn.execute(
            "UPDATE facts SET valid_to = ?, status = ? WHERE id = ?",
            (to_utc_iso(valid_to), status.value, fact_id),
        )
        self.conn.commit()

    def invalidate_fact(
        self,
        fact_id: int,
        invalidated_at: datetime,
        status: FactStatus = FactStatus.SUPERSEDED,
    ) -> None:
        """Mark a fact as invalidated on the recording timeline (for corrections/retractions)."""
        self.conn.execute(
            "UPDATE facts SET invalidated_at = ?, status = ? WHERE id = ?",
            (to_utc_iso(invalidated_at), status.value, fact_id),
        )
        self.conn.commit()

    def set_status(self, fact_id: int, status: FactStatus) -> None:
        self.conn.execute("UPDATE facts SET status = ? WHERE id = ?", (status.value, fact_id))
        self.conn.commit()

    def delete_fact(self, fact_id: int) -> bool:
        """Hard-delete a fact and its FTS5, vector, and provenance entries."""
        self.conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact_id,))
        self.conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
        cur = self.conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_user_data(
        self,
        user_id: str,
        fact_ids: Sequence[int] | None = None,
        delete_events: bool = True,
    ) -> dict[str, int]:
        """Hard-delete facts (all or selected) and optionally all events for a user."""
        if fact_ids is None:
            rows = self.conn.execute(
                "SELECT id FROM facts WHERE user_id = ?", (user_id,)
            ).fetchall()
            target_ids = [int(r["id"]) for r in rows]
        else:
            target_ids = list(fact_ids)

        deleted_facts = 0
        for fid in target_ids:
            self.conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fid,))
            self.conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fid,))
            cur = self.conn.execute(
                "DELETE FROM facts WHERE id = ? AND user_id = ?", (fid, user_id)
            )
            deleted_facts += cur.rowcount

        deleted_events = 0
        if delete_events and fact_ids is None:
            cur = self.conn.execute("DELETE FROM events WHERE user_id = ?", (user_id,))
            deleted_events = cur.rowcount

        self.conn.commit()
        return {"deleted_facts": deleted_facts, "deleted_events": deleted_events}

    def get_sources(self, fact_id: int) -> list[tuple[Event, str]]:
        """Return supporting (Event, quote) pairs for a fact, ordered by event time."""
        rows = self.conn.execute(
            """
            SELECT e.*, fs.quote
            FROM fact_sources fs
            JOIN events e ON e.id = fs.event_id
            WHERE fs.fact_id = ?
            ORDER BY e.said_at ASC, e.id ASC
            """,
            (fact_id,),
        ).fetchall()
        return [(self._row_to_event(r), str(r["quote"])) for r in rows]

    def search_fts(self, user_id: str, query: str, limit: int = 20) -> list[tuple[int, float]]:
        """Search facts_fts using BM25; returns (fact_id, positive_score) pairs."""
        fts_query = _safe_fts_query(query)
        if not fts_query:
            return []
        rows = self.conn.execute(
            """
            SELECT fact_id, bm25(facts_fts) AS rank
            FROM facts_fts
            WHERE user_id = ? AND facts_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (user_id, fts_query, limit),
        ).fetchall()
        # bm25() returns negative values where more negative = better match
        return [(int(r["fact_id"]), float(-r["rank"])) for r in rows]

    def search_vec(self, embedding: list[float], limit: int = 20) -> list[tuple[int, float]]:
        """Search facts_vec using KNN; returns (fact_id, distance) pairs."""
        rows = self.conn.execute(
            """
            SELECT fact_id, distance
            FROM facts_vec
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance ASC
            """,
            (sqlite_vec.serialize_float32(embedding), limit),
        ).fetchall()
        return [(int(r["fact_id"]), float(r["distance"])) for r in rows]
