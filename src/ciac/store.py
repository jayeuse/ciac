"""SQLiteStore implementation and FTS5 query sanitization."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ciac.types import BufferStatus, RawBufferItem, Record

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ciac_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    kind TEXT NOT NULL,
    search_text TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    embedding BLOB,
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance >= 0.0 AND importance <= 1.0),
    pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    supersedes_id TEXT REFERENCES records(id),
    source_type TEXT NOT NULL DEFAULT '',
    source_id TEXT NOT NULL DEFAULT '',
    embedding_model TEXT NOT NULL DEFAULT '',
    schema_version INTEGER NOT NULL DEFAULT 1,
    valid_from TEXT,
    valid_until TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_ns_kind
    ON records(namespace, kind);

CREATE INDEX IF NOT EXISTS idx_records_ns_pinned
    ON records(namespace, pinned)
    WHERE pinned = 1;

CREATE INDEX IF NOT EXISTS idx_records_supersedes
    ON records(supersedes_id)
    WHERE supersedes_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_records_ns_valid
    ON records(namespace, valid_from, valid_until);

CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    search_text,
    content='records',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS records_ai AFTER INSERT ON records BEGIN
    INSERT INTO records_fts(rowid, search_text) VALUES (new.rowid, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS records_ad AFTER DELETE ON records BEGIN
    INSERT INTO records_fts(records_fts, rowid, search_text)
    VALUES ('delete', old.rowid, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS records_au AFTER UPDATE OF search_text ON records BEGIN
    INSERT INTO records_fts(records_fts, rowid, search_text)
    VALUES ('delete', old.rowid, old.search_text);
    INSERT INTO records_fts(rowid, search_text) VALUES (new.rowid, new.search_text);
END;

CREATE TABLE IF NOT EXISTS raw_buffer (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'memory',
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    source_type TEXT NOT NULL DEFAULT '',
    source_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'compacted', 'failed')),
    created_at TEXT NOT NULL,
    compacted_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_raw_buffer_ns_status_created
    ON raw_buffer(namespace, status, created_at);
"""

_RECORD_COLUMNS = (
    "r.id, r.namespace, r.kind, r.search_text, r.payload_json, r.importance, r.pinned, "
    "r.version, r.supersedes_id, r.source_type, r.source_id, r.embedding_model, "
    "r.schema_version, r.valid_from, r.valid_until, r.created_at, r.updated_at"
)

_ACTIVE_WHERE = """
    r.namespace = ?
    AND r.is_active = 1
    AND (r.valid_from IS NULL OR r.valid_from <= ?)
    AND (r.valid_until IS NULL OR r.valid_until > ?)
"""


def to_utc_iso(dt: datetime) -> str:
    """Normalize an aware or naive datetime to canonical UTC ISO-8601 text."""
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def from_utc_iso(value: str | None) -> datetime | None:
    """Parse canonical UTC ISO-8601 text into a UTC-aware datetime."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def encode_embedding(vector: Sequence[float] | None) -> bytes | None:
    """Serialize a float sequence into little-endian float32 bytes."""
    if vector is None:
        return None
    arr = np.asarray(vector, dtype="<f4")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Embedding vector must be a non-empty 1D sequence.")
    return arr.tobytes()


def decode_embedding(blob: bytes) -> NDArray[np.float32]:
    """Deserialize little-endian float32 bytes into a 1D NumPy float32 array."""
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


def sanitize_fts_query(query: str) -> str | None:
    """Sanitize a free-form query into safe quoted FTS5 OR terms."""
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return None

    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            deduped.append(token)

    content_tokens = [tok for tok in deduped if tok.lower() not in _STOPWORDS]
    selected = content_tokens if content_tokens else deduped
    return " OR ".join(f'"{tok}"' for tok in selected)


def _row_to_record(row: sqlite3.Row) -> Record:
    return Record(
        id=str(row["id"]),
        namespace=str(row["namespace"]),
        kind=str(row["kind"]),
        search_text=str(row["search_text"]),
        payload=cast(dict[str, Any], json.loads(row["payload_json"])),
        importance=float(row["importance"]),
        pinned=bool(row["pinned"]),
        version=int(row["version"]),
        supersedes_id=row["supersedes_id"],
        source_type=str(row["source_type"]),
        source_id=str(row["source_id"]),
        embedding_model=str(row["embedding_model"]),
        schema_version=int(row["schema_version"]),
        valid_from=from_utc_iso(row["valid_from"]),
        valid_until=from_utc_iso(row["valid_until"]),
        created_at=from_utc_iso(row["created_at"]),
        updated_at=from_utc_iso(row["updated_at"]),
    )


def _row_to_buffer_item(row: sqlite3.Row) -> RawBufferItem:
    created_at = from_utc_iso(row["created_at"])
    assert created_at is not None
    return RawBufferItem(
        id=str(row["id"]),
        namespace=str(row["namespace"]),
        kind=str(row["kind"]),
        content=str(row["content"]),
        metadata=cast(dict[str, Any], json.loads(row["metadata_json"])),
        source_type=str(row["source_type"]),
        source_id=str(row["source_id"]),
        status=cast(BufferStatus, row["status"]),
        created_at=created_at,
        compacted_at=from_utc_iso(row["compacted_at"]),
    )


class SQLiteStore:
    """In-process SQLite store with FTS5 sync and short-term raw buffer."""

    conn: sqlite3.Connection

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        path_str = str(db_path)
        if path_str != ":memory:" and not path_str.startswith("file:"):
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path_str)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        self.conn.executescript(_SCHEMA_SQL)
        self._migrate_schema()
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_records_ns_active_pinned "
            "ON records(namespace, is_active, pinned) WHERE is_active = 1"
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO ciac_meta (key, value) VALUES ('schema_version', '2')"
        )
        self.conn.commit()

    def _migrate_schema(self) -> None:
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(records)").fetchall()}
        if "is_active" not in cols:
            self.conn.execute(
                "ALTER TABLE records ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1 "
                "CHECK (is_active IN (0, 1))"
            )
            self.conn.execute(
                "UPDATE records SET is_active = 0 "
                "WHERE id IN (SELECT supersedes_id FROM records WHERE supersedes_id IS NOT NULL)"
            )

    def put_records(
        self,
        records: Sequence[Record],
        embeddings: Sequence[Sequence[float] | None] | None = None,
    ) -> None:
        if embeddings is not None and len(embeddings) != len(records):
            raise ValueError("embeddings length must match records length.")
        if not records:
            return

        now_str = to_utc_iso(datetime.now(UTC))
        sql = """
        INSERT INTO records (
            id, namespace, kind, search_text, payload_json, embedding,
            importance, pinned, version, supersedes_id, source_type, source_id,
            embedding_model, schema_version, valid_from, valid_until, is_active,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            namespace = excluded.namespace,
            kind = excluded.kind,
            search_text = excluded.search_text,
            payload_json = excluded.payload_json,
            embedding = COALESCE(excluded.embedding, records.embedding),
            importance = excluded.importance,
            pinned = excluded.pinned,
            version = excluded.version,
            supersedes_id = excluded.supersedes_id,
            source_type = excluded.source_type,
            source_id = excluded.source_id,
            embedding_model = excluded.embedding_model,
            schema_version = excluded.schema_version,
            valid_from = excluded.valid_from,
            valid_until = excluded.valid_until,
            is_active = 1,
            updated_at = excluded.updated_at
        """

        rows: list[tuple[Any, ...]] = []
        superseded_targets: list[tuple[str]] = []
        for idx, rec in enumerate(records):
            emb = embeddings[idx] if embeddings is not None else None
            created_str = to_utc_iso(rec.created_at) if rec.created_at is not None else now_str
            updated_str = to_utc_iso(rec.updated_at) if rec.updated_at is not None else created_str
            if rec.supersedes_id is not None:
                superseded_targets.append((rec.supersedes_id,))
            rows.append(
                (
                    rec.id,
                    rec.namespace,
                    rec.kind,
                    rec.search_text,
                    json.dumps(rec.payload, sort_keys=True, separators=(",", ":")),
                    encode_embedding(emb),
                    float(rec.importance),
                    1 if rec.pinned else 0,
                    int(rec.version),
                    rec.supersedes_id,
                    rec.source_type,
                    rec.source_id,
                    rec.embedding_model,
                    int(rec.schema_version),
                    to_utc_iso(rec.valid_from) if rec.valid_from is not None else None,
                    to_utc_iso(rec.valid_until) if rec.valid_until is not None else None,
                    created_str,
                    updated_str,
                )
            )

        with self.conn:
            self.conn.executemany(sql, rows)
            if superseded_targets:
                self.conn.executemany(
                    "UPDATE records SET is_active = 0 WHERE id = ?",
                    superseded_targets,
                )

    def get_record(self, record_id: str) -> Record | None:
        row = self.conn.execute(
            f"SELECT {_RECORD_COLUMNS} FROM records r WHERE r.id = ?",
            (record_id,),
        ).fetchone()
        return _row_to_record(row) if row is not None else None

    def delete_record(self, record_id: str) -> bool:
        with self.conn:
            cursor = self.conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
        return cursor.rowcount > 0

    def get_pinned_records(self, namespace: str, *, now: datetime) -> list[Record]:
        now_iso = to_utc_iso(now)
        rows = self.conn.execute(
            f"""
            SELECT {_RECORD_COLUMNS}
            FROM records r
            WHERE {_ACTIVE_WHERE}
              AND r.pinned = 1
            ORDER BY r.kind ASC, r.id ASC
            """,
            (namespace, now_iso, now_iso),
        ).fetchall()
        return [_row_to_record(row) for row in rows]

    def search_lexical(
        self,
        namespace: str,
        query: str,
        *,
        now: datetime,
        limit: int = 50,
    ) -> list[tuple[Record, float]]:
        fts_query = sanitize_fts_query(query)
        if fts_query is None or limit <= 0:
            return []

        now_iso = to_utc_iso(now)
        rows = self.conn.execute(
            f"""
            SELECT {_RECORD_COLUMNS}, bm25(records_fts) AS raw_bm25
            FROM records_fts
            JOIN records r ON r.rowid = records_fts.rowid
            WHERE records_fts MATCH ?
              AND {_ACTIVE_WHERE}
              AND r.pinned = 0
            ORDER BY raw_bm25 ASC, r.id ASC
            LIMIT ?
            """,
            (fts_query, namespace, now_iso, now_iso, limit),
        ).fetchall()
        # FTS5 bm25() is negative (more negative = stronger match); invert to positive.
        return [(_row_to_record(row), -float(row["raw_bm25"])) for row in rows]

    def get_vector_candidates(
        self,
        namespace: str,
        *,
        embedding_model: str,
        now: datetime,
    ) -> list[tuple[Record, NDArray[np.float32]]]:
        now_iso = to_utc_iso(now)
        rows = self.conn.execute(
            f"""
            SELECT {_RECORD_COLUMNS}, r.embedding
            FROM records r
            WHERE {_ACTIVE_WHERE}
              AND r.pinned = 0
              AND r.embedding IS NOT NULL
              AND r.embedding_model = ?
            ORDER BY r.id ASC
            """,
            (namespace, now_iso, now_iso, embedding_model),
        ).fetchall()
        return [(_row_to_record(row), decode_embedding(bytes(row["embedding"]))) for row in rows]

    def list_mismatched_embedding_records(
        self,
        namespace: str,
        *,
        embedding_model: str,
        now: datetime,
    ) -> list[Record]:
        now_iso = to_utc_iso(now)
        rows = self.conn.execute(
            f"""
            SELECT {_RECORD_COLUMNS}
            FROM records r
            WHERE {_ACTIVE_WHERE}
              AND r.pinned = 0
              AND r.embedding_model != ''
              AND r.embedding_model != ?
            ORDER BY r.id ASC
            """,
            (namespace, now_iso, now_iso, embedding_model),
        ).fetchall()
        return [_row_to_record(row) for row in rows]

    def append_raw_buffer(self, item: RawBufferItem) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO raw_buffer (
                    id, namespace, kind, content, metadata_json,
                    source_type, source_id, status, created_at, compacted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.id,
                    item.namespace,
                    item.kind,
                    item.content,
                    json.dumps(item.metadata, sort_keys=True, separators=(",", ":")),
                    item.source_type,
                    item.source_id,
                    item.status,
                    to_utc_iso(item.created_at),
                    to_utc_iso(item.compacted_at) if item.compacted_at is not None else None,
                ),
            )

    def get_pending_buffer(
        self,
        namespace: str,
        *,
        limit: int = 10,
    ) -> list[RawBufferItem]:
        if limit <= 0:
            return []
        rows = self.conn.execute(
            """
            SELECT id, namespace, kind, content, metadata_json,
                   source_type, source_id, status, created_at, compacted_at
            FROM raw_buffer
            WHERE namespace = ?
              AND status = 'pending'
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (namespace, limit),
        ).fetchall()
        return [_row_to_buffer_item(row) for row in reversed(rows)]

    def mark_buffer_status(
        self,
        item_id: str,
        status: BufferStatus,
        *,
        compacted_at: datetime | None = None,
    ) -> None:
        compacted_str = to_utc_iso(compacted_at) if compacted_at is not None else None
        with self.conn:
            self.conn.execute(
                """
                UPDATE raw_buffer
                SET status = ?, compacted_at = COALESCE(?, compacted_at)
                WHERE id = ?
                """,
                (status, compacted_str, item_id),
            )

    def list_active_records(
        self,
        namespace: str,
        *,
        kind: str | None = None,
        now: datetime | None = None,
    ) -> list[Record]:
        clauses = ["r.namespace = ?", "r.is_active = 1"]
        params: list[Any] = [namespace]
        if kind is not None:
            clauses.append("r.kind = ?")
            params.append(kind)
        if now is not None:
            now_iso = to_utc_iso(now)
            clauses.append("(r.valid_from IS NULL OR r.valid_from <= ?)")
            clauses.append("(r.valid_until IS NULL OR r.valid_until > ?)")
            params.extend((now_iso, now_iso))

        where_sql = " AND ".join(clauses)
        rows = self.conn.execute(
            f"""
            SELECT {_RECORD_COLUMNS}
            FROM records r
            WHERE {where_sql}
            ORDER BY r.updated_at DESC, r.id ASC
            """,
            params,
        ).fetchall()
        return [_row_to_record(row) for row in rows]

    def update_embeddings(
        self,
        updates: Sequence[tuple[str, Sequence[float]]],
        *,
        embedding_model: str,
    ) -> int:
        if not updates:
            return 0
        now_str = to_utc_iso(datetime.now(UTC))
        updated_count = 0
        with self.conn:
            for record_id, vector in updates:
                cursor = self.conn.execute(
                    """
                    UPDATE records
                    SET embedding = ?, embedding_model = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (encode_embedding(vector), embedding_model, now_str, record_id),
                )
                updated_count += cursor.rowcount
        return updated_count

    def close(self) -> None:
        self.conn.close()
