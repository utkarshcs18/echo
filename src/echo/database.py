"""SQLite connection, schema initialization, FTS5, and sqlite-vec setup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec

DEFAULT_EMBEDDING_DIM = 384


def connect(path: str | Path = ":memory:", embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys, WAL mode, sqlite-vec, and schema initialized."""
    
    db_path = str(path)
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if db_path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")

    conn.enable_load_extension(True)
    
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)

    init_schema(conn, embedding_dim=embedding_dim)
    return conn


def init_schema(conn: sqlite3.Connection, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
    """Create all Echo tables, indexes, FTS5 table, and vec0 virtual table if missing."""
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            said_at TEXT NOT NULL,
            dedupe_key TEXT
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_events_dedupe
            ON events(user_id, dedupe_key)
            WHERE dedupe_key IS NOT NULL;

        CREATE INDEX IF NOT EXISTS idx_events_user_said
            ON events(user_id, said_at);

        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            value TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            recorded_at TEXT NOT NULL,
            invalidated_at TEXT,
            source_type TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_facts_user_status
            ON facts(user_id, status);

        CREATE INDEX IF NOT EXISTS idx_facts_lookup
            ON facts(user_id, subject, predicate);

        CREATE TABLE IF NOT EXISTS fact_sources (
            fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
            event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
            quote TEXT NOT NULL,
            PRIMARY KEY (fact_id, event_id)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
            fact_id UNINDEXED,
            user_id UNINDEXED,
            content
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(
            fact_id INTEGER PRIMARY KEY,
            embedding float[{embedding_dim}]
        );
        """
    )
    conn.commit()
