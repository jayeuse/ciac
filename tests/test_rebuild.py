"""Tests for safe embedding re-indexing via Ciac.rebuild_embeddings()."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from ciac import Ciac, IngestItem, InterpretPolicy, KindPolicy, Record, SQLiteStore


def _dt(offset_minutes: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=offset_minutes)


class _ModelEmbedder:
    def __init__(self, model_id: str, axis: int) -> None:
        self._model_id = model_id
        self.axis = axis
        self.document_calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_query(self, text: str) -> Sequence[float]:
        if self.axis == 0:
            return [1.0, 0.0] if "espresso" in text.lower() else [0.0, 1.0]
        return [0.0, 1.0] if "espresso" in text.lower() or "coffee" in text.lower() else [1.0, 0.0]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        batch = list(texts)
        self.document_calls.append(batch)
        return [
            ([0.0, 1.0] if self.axis == 1 and "espresso" in t.lower() else [1.0, 0.0])
            for t in batch
        ]


def test_rebuild_embeddings_resolves_mismatch_and_restores_vector_retrieval() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    emb_v1 = _ModelEmbedder("embed-v1", axis=0)
    emb_v2 = _ModelEmbedder("embed-v2", axis=1)

    client1 = Ciac(store=store, embedder=emb_v1)
    client1.ingest(
        "docs",
        [
            IngestItem(id="r1", search_text="espresso extraction guide"),
            IngestItem(id="r2", search_text="unrelated weather forecast"),
        ],
        now=now,
    )

    with Ciac(store=store, embedder=emb_v2) as client2:
        before = client2.interpret("docs", "coffee", now=now)
        assert any(f.kind == "embedding_mismatch" for f in before.trace.flags)
        assert before.evidence_status == "none"

        rebuild_res = client2.rebuild_embeddings("docs")
        assert rebuild_res.namespace == "docs"
        assert rebuild_res.embedding_model == "embed-v2"
        assert rebuild_res.updated_count == 2
        assert rebuild_res.skipped_count == 0

        after = client2.interpret("docs", "coffee", now=now)
        assert not any(f.kind == "embedding_mismatch" for f in after.trace.flags)
        assert after.evidence_status == "high"
        assert "espresso extraction guide" in after.dynamic_context


def test_rebuild_embeddings_only_mismatched_respects_batch_size_and_skips_inactive() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    emb_v2 = _ModelEmbedder("embed-v2", axis=1)

    store.put_records(
        [
            Record(
                id="old-inactive",
                namespace="ns",
                kind="memory",
                search_text="superseded espresso note",
                embedding_model="embed-v1",
                created_at=now,
            ),
            Record(
                id="active-v1-a",
                namespace="ns",
                kind="memory",
                search_text="espresso v1 a",
                supersedes_id="old-inactive",
                version=2,
                embedding_model="embed-v1",
                created_at=now,
            ),
            Record(
                id="active-v1-b",
                namespace="ns",
                kind="memory",
                search_text="espresso v1 b",
                embedding_model="embed-v1",
                created_at=now,
            ),
            Record(
                id="already-v2",
                namespace="ns",
                kind="memory",
                search_text="espresso already v2",
                embedding_model="embed-v2",
                created_at=now,
            ),
        ],
        embeddings=[[1.0, 0.0]] * 4,
    )

    with Ciac(store=store, embedder=emb_v2) as client:
        res = client.rebuild_embeddings("ns", batch_size=1, only_mismatched=True)
        assert res.updated_count == 2
        assert res.skipped_count == 1
        assert len(emb_v2.document_calls) == 2
        assert all(len(batch) == 1 for batch in emb_v2.document_calls)

        inactive_model = store.conn.execute(
            "SELECT embedding_model FROM records WHERE id = 'old-inactive'"
        ).fetchone()[0]
        assert inactive_model == "embed-v1"


def test_rebuild_embeddings_validates_embedder_and_batch_size() -> None:
    with Ciac(":memory:") as client:
        with pytest.raises(ValueError, match="Embedder"):
            client.rebuild_embeddings("ns")
        with pytest.raises(ValueError, match="batch_size"):
            client.rebuild_embeddings(
                "ns",
                batch_size=0,
                embedder=_ModelEmbedder("embed-v1", axis=0),
            )


def test_rebuild_embeddings_preserves_updated_at_and_stale_flag() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    old_time = now - timedelta(hours=5)
    emb_v1 = _ModelEmbedder("embed-v1", axis=0)
    emb_v2 = _ModelEmbedder("embed-v2", axis=1)

    client1 = Ciac(store=store, embedder=emb_v1)
    client1.ingest(
        "ns",
        [IngestItem(id="old-doc", search_text="espresso old reading", kind="knowledge")],
        now=old_time,
    )

    policy = InterpretPolicy(
        kind_policies={"knowledge": KindPolicy(stale_after_seconds=3600.0)}
    )
    with Ciac(store=store, embedder=emb_v2, policy=policy) as client2:
        res = client2.rebuild_embeddings("ns")
        assert res.updated_count == 1

        stored = store.get_record("old-doc")
        assert stored is not None
        assert stored.updated_at == old_time

        ctx = client2.interpret("ns", "coffee", now=now)
        assert any(f.kind == "stale" and "old-doc" in f.record_ids for f in ctx.trace.flags)
