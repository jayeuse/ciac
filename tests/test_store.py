"""Tests for SQLiteStore DDL, FTS5 sync, filtering, embeddings, and raw_buffer."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ciac.protocols import Store
from ciac.store import SQLiteStore, sanitize_fts_query
from ciac.types import RawBufferItem, Record


def _dt(offset_hours: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) + timedelta(hours=offset_hours)


def test_sqlite_store_satisfies_store_protocol_and_initializes_wal_and_tables(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ciac.db"
    store = SQLiteStore(db_path)
    try:
        assert isinstance(store, Store)
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        tables = {
            row[0]
            for row in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        assert {"ciac_meta", "records", "records_fts", "raw_buffer"}.issubset(tables)
    finally:
        store.close()


def test_fts5_stays_synced_on_insert_update_and_delete() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        rec = Record(
            id="r1",
            namespace="user:1",
            kind="memory",
            search_text="Jay likes espresso every morning",
            payload={"drink": "espresso"},
            created_at=now,
            updated_at=now,
        )
        store.put_records([rec])

        hits = store.search_lexical("user:1", "espresso", now=now)
        assert len(hits) == 1
        assert hits[0][0].id == "r1"
        assert hits[0][1] > 0.0

        updated = Record(
            id="r1",
            namespace="user:1",
            kind="memory",
            search_text="Jay drinks matcha tea now",
            payload={"drink": "matcha"},
            version=2,
            created_at=now,
            updated_at=now + timedelta(minutes=5),
        )
        store.put_records([updated])

        assert store.search_lexical("user:1", "espresso", now=now) == []
        matcha_hits = store.search_lexical("user:1", "matcha", now=now)
        assert [r.id for r, _ in matcha_hits] == ["r1"]

        assert store.delete_record("r1") is True
        assert store.delete_record("r1") is False
        assert store.get_record("r1") is None
        assert store.search_lexical("user:1", "matcha", now=now) == []
    finally:
        store.close()


def test_namespace_isolation_across_all_queries() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        store.put_records(
            [
                Record(
                    id="r_a",
                    namespace="ns_a",
                    kind="memory",
                    search_text="espresso pinned rule",
                    pinned=True,
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="r_a_dyn",
                    namespace="ns_a",
                    kind="memory",
                    search_text="espresso dynamic fact",
                    pinned=False,
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="r_b",
                    namespace="ns_b",
                    kind="memory",
                    search_text="espresso secret in ns_b",
                    pinned=True,
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="r_b_dyn",
                    namespace="ns_b",
                    kind="memory",
                    search_text="espresso dynamic in ns_b",
                    pinned=False,
                    embedding_model="m1",
                    created_at=now,
                ),
            ],
            embeddings=[
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
            ],
        )
        store.append_raw_buffer(
            RawBufferItem(
                id="b_a",
                namespace="ns_a",
                kind="memory",
                content="hello a",
                metadata={},
                source_type="chat",
                source_id="1",
                status="pending",
                created_at=now,
            )
        )
        store.append_raw_buffer(
            RawBufferItem(
                id="b_b",
                namespace="ns_b",
                kind="memory",
                content="hello b",
                metadata={},
                source_type="chat",
                source_id="2",
                status="pending",
                created_at=now,
            )
        )

        assert [r.id for r in store.get_pinned_records("ns_a", now=now)] == ["r_a"]
        assert [r.id for r, _ in store.search_lexical("ns_a", "espresso", now=now)] == ["r_a_dyn"]
        assert [
            r.id for r, _ in store.get_vector_candidates("ns_a", embedding_model="m1", now=now)
        ] == ["r_a_dyn"]
        assert [b.id for b in store.get_pending_buffer("ns_a")] == ["b_a"]
    finally:
        store.close()


def test_active_filtering_excludes_superseded_expired_future_and_pinned_from_dynamic() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        store.put_records(
            [
                Record(
                    id="old",
                    namespace="ns",
                    kind="memory",
                    search_text="signal alpha old",
                    embedding_model="m1",
                    created_at=now - timedelta(days=2),
                ),
                Record(
                    id="new",
                    namespace="ns",
                    kind="memory",
                    search_text="signal alpha new",
                    supersedes_id="old",
                    version=2,
                    embedding_model="m1",
                    created_at=now - timedelta(days=1),
                ),
                Record(
                    id="expired",
                    namespace="ns",
                    kind="memory",
                    search_text="signal alpha expired",
                    valid_until=now,
                    embedding_model="m1",
                    created_at=now - timedelta(days=3),
                ),
                Record(
                    id="future",
                    namespace="ns",
                    kind="memory",
                    search_text="signal alpha future",
                    valid_from=now + timedelta(minutes=1),
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="pinned_b",
                    namespace="ns",
                    kind="z_rule",
                    search_text="signal alpha pinned b",
                    pinned=True,
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="pinned_a",
                    namespace="ns",
                    kind="a_rule",
                    search_text="signal alpha pinned a",
                    pinned=True,
                    embedding_model="m1",
                    created_at=now,
                ),
            ],
            embeddings=[[1.0, 0.0]] * 6,
        )

        pinned = store.get_pinned_records("ns", now=now)
        assert [r.id for r in pinned] == ["pinned_a", "pinned_b"]

        lexical_ids = [r.id for r, _ in store.search_lexical("ns", "signal alpha", now=now)]
        assert lexical_ids == ["new"]

        vector_ids = [
            r.id for r, _ in store.get_vector_candidates("ns", embedding_model="m1", now=now)
        ]
        assert vector_ids == ["new"]
    finally:
        store.close()


@pytest.mark.parametrize(
    ("raw_query", "expected_non_empty"),
    [
        ("", False),
        ("   ??? \"\" ***   ", False),
        ("C++ foo-bar? \"hello\" AND OR NOT", True),
        ("what is the", True),
        ("What is Jay's espresso habit?", True),
    ],
)
def test_sanitize_fts_query_handles_punctuation_and_stopwords(
    raw_query: str, expected_non_empty: bool
) -> None:
    sanitized = sanitize_fts_query(raw_query)
    if not expected_non_empty:
        assert sanitized is None
        return

    assert sanitized is not None
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        conn.execute("INSERT INTO t VALUES ('Jay espresso habit c foo bar hello what is the')")
        rows = conn.execute("SELECT x FROM t WHERE t MATCH ?", (sanitized,)).fetchall()
        assert len(rows) == 1
    finally:
        conn.close()


def test_sanitize_fts_query_strips_stopwords_when_content_words_exist() -> None:
    sanitized = sanitize_fts_query("what is the espresso")
    assert sanitized == '"espresso"'


def test_float32_embedding_round_trip_and_mismatch_listing() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    vec = [0.25, -0.5, 0.75, 1.0]
    try:
        store.put_records(
            [
                Record(
                    id="r_match",
                    namespace="ns",
                    kind="knowledge",
                    search_text="match",
                    embedding_model="nomic-v1",
                    created_at=now,
                ),
                Record(
                    id="r_mismatch",
                    namespace="ns",
                    kind="knowledge",
                    search_text="old model",
                    embedding_model="old-model",
                    created_at=now,
                ),
                Record(
                    id="r_no_emb",
                    namespace="ns",
                    kind="knowledge",
                    search_text="lexical only",
                    embedding_model="",
                    created_at=now,
                ),
            ],
            embeddings=[vec, vec, None],
        )

        candidates = store.get_vector_candidates("ns", embedding_model="nomic-v1", now=now)
        assert len(candidates) == 1
        rec, arr = candidates[0]
        assert rec.id == "r_match"
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, np.array(vec, dtype=np.float32))

        mismatched = store.list_mismatched_embedding_records(
            "ns", embedding_model="nomic-v1", now=now
        )
        assert [r.id for r in mismatched] == ["r_mismatch"]
    finally:
        store.close()


def test_raw_buffer_append_order_limit_and_status_transitions() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        for i in range(4):
            store.append_raw_buffer(
                RawBufferItem(
                    id=f"b{i}",
                    namespace="ns",
                    kind="memory",
                    content=f"turn {i}",
                    metadata={"turn": i},
                    source_type="chat",
                    source_id=f"msg-{i}",
                    status="pending",
                    created_at=now + timedelta(seconds=i),
                )
            )

        latest_two = store.get_pending_buffer("ns", limit=2)
        assert [item.id for item in latest_two] == ["b2", "b3"]

        store.mark_buffer_status("b2", "compacted", compacted_at=now + timedelta(minutes=1))
        store.mark_buffer_status("b1", "failed")

        remaining = store.get_pending_buffer("ns", limit=10)
        assert [item.id for item in remaining] == ["b0", "b3"]
    finally:
        store.close()


def test_is_active_column_index_atomic_supersede_and_v1_migration(tmp_path: Path) -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        cols = {row[1] for row in store.conn.execute("PRAGMA table_info(records)").fetchall()}
        assert "is_active" in cols

        indexes = {
            row[0]
            for row in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_records_ns_active_pinned" in indexes

        store.put_records(
            [
                Record(
                    id="old",
                    namespace="ns",
                    kind="memory",
                    search_text="v1 fact",
                    created_at=now,
                ),
                Record(
                    id="new",
                    namespace="ns",
                    kind="memory",
                    search_text="v2 fact",
                    supersedes_id="old",
                    version=2,
                    created_at=now,
                ),
            ]
        )
        old_active = store.conn.execute(
            "SELECT is_active FROM records WHERE id = 'old'"
        ).fetchone()[0]
        new_active = store.conn.execute(
            "SELECT is_active FROM records WHERE id = 'new'"
        ).fetchone()[0]
        assert old_active == 0
        assert new_active == 1
    finally:
        store.close()

    # Simulate a pre-existing Stage 1 (v1) SQLite file lacking is_active.
    v1_db = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(v1_db))
    conn.executescript(
        """
        CREATE TABLE ciac_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO ciac_meta VALUES ('schema_version', '1');
        CREATE TABLE records (
            id TEXT PRIMARY KEY,
            namespace TEXT NOT NULL,
            kind TEXT NOT NULL,
            search_text TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            embedding BLOB,
            importance REAL NOT NULL DEFAULT 0.5,
            pinned INTEGER NOT NULL DEFAULT 0,
            version INTEGER NOT NULL DEFAULT 1,
            supersedes_id TEXT REFERENCES records(id),
            source_type TEXT NOT NULL DEFAULT '',
            source_id TEXT NOT NULL DEFAULT '',
            embedding_model TEXT NOT NULL DEFAULT '',
            schema_version INTEGER NOT NULL DEFAULT 1,
            valid_from TEXT,
            valid_until TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE records_fts USING fts5(
            search_text, content='records', content_rowid='rowid', tokenize='porter unicode61'
        );
        INSERT INTO records (
            id, namespace, kind, search_text, supersedes_id, created_at, updated_at
        ) VALUES (
            'v1_old', 'ns', 'memory', 'coffee espresso', NULL,
            '2026-11-29T12:00:00.000000Z', '2026-11-29T12:00:00.000000Z'
        );
        INSERT INTO records (
            id, namespace, kind, search_text, supersedes_id, created_at, updated_at
        ) VALUES (
            'v1_new', 'ns', 'memory', 'coffee matcha', 'v1_old',
            '2026-11-29T12:05:00.000000Z', '2026-11-29T12:05:00.000000Z'
        );
        INSERT INTO records_fts(rowid, search_text) SELECT rowid, search_text FROM records;
        """
    )
    conn.commit()
    conn.close()

    migrated = SQLiteStore(v1_db)
    try:
        version_row = migrated.conn.execute(
            "SELECT value FROM ciac_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert version_row[0] == "2"
        active_ids = [r.id for r in migrated.list_active_records("ns")]
        assert active_ids == ["v1_new"]
        lex_ids = [r.id for r, _ in migrated.search_lexical("ns", "coffee", now=now)]
        assert lex_ids == ["v1_new"]
    finally:
        migrated.close()


def test_list_active_records_and_update_embeddings_without_fts_churn() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    try:
        store.put_records(
            [
                Record(
                    id="k1",
                    namespace="ns",
                    kind="knowledge",
                    search_text="alpha doc",
                    embedding_model="m1",
                    created_at=now,
                ),
                Record(
                    id="m1",
                    namespace="ns",
                    kind="memory",
                    search_text="alpha mem",
                    embedding_model="m1",
                    valid_until=now + timedelta(hours=1),
                    created_at=now,
                ),
                Record(
                    id="m_exp",
                    namespace="ns",
                    kind="memory",
                    search_text="alpha expired",
                    embedding_model="m1",
                    valid_until=now - timedelta(seconds=1),
                    created_at=now - timedelta(hours=2),
                ),
            ],
            embeddings=[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        )

        assert {r.id for r in store.list_active_records("ns")} == {"k1", "m1", "m_exp"}
        assert [r.id for r in store.list_active_records("ns", kind="knowledge", now=now)] == ["k1"]
        assert {r.id for r in store.list_active_records("ns", now=now)} == {"k1", "m1"}

        updated_count = store.update_embeddings(
            [("k1", [0.0, 1.0]), ("missing", [0.5, 0.5])],
            embedding_model="m2",
        )
        assert updated_count == 1
        assert [
            r.id for r, _ in store.get_vector_candidates("ns", embedding_model="m2", now=now)
        ] == ["k1"]
        assert [r.id for r, _ in store.search_lexical("ns", "alpha", now=now)] == ["k1", "m1"]
    finally:
        store.close()
