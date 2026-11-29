"""Tests for deterministic RuleCompiler and Ciac.ingest()."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from ciac.client import Ciac
from ciac.compilers import RuleCompiler, chunk_text
from ciac.store import SQLiteStore
from ciac.types import IngestItem


def _dt(offset_minutes: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=offset_minutes)


class _BatchCountingEmbedder:
    def __init__(self, model_id: str = "batch-embed-v1") -> None:
        self._model_id = model_id
        self.document_calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_query(self, text: str) -> Sequence[float]:
        return [1.0, 0.0] if "espresso" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        batch = list(texts)
        self.document_calls.append(batch)
        return [self.embed_query(t) for t in batch]


def test_deterministic_ingest_supports_mixed_inputs_batches_embeddings_and_syncs_fts5() -> None:
    embedder = _BatchCountingEmbedder()
    now = _dt()

    with Ciac(":memory:", embedder=embedder) as client:
        res = client.ingest(
            "docs",
            [
                "Plain string espresso guide",
                {
                    "id": "dict-1",
                    "search_text": "Structured dict espresso ratio 1:2",
                    "payload": {"ratio": "1:2"},
                    "importance": 0.8,
                },
                IngestItem(
                    id="item-1",
                    search_text="Pinned espresso rule",
                    kind="rule",
                    pinned=True,
                    source_type="manual",
                    source_id="src-1",
                ),
            ],
            kind="knowledge",
            now=now,
        )

        assert len(res.inserted_ids) == 3
        assert res.superseded_ids == ()
        assert res.unchanged_ids == ()
        assert res.chunk_count == 3
        assert len(embedder.document_calls) == 1
        assert len(embedder.document_calls[0]) == 3

        stored = client.store.get_record("item-1")
        assert stored is not None
        assert stored.embedding_model == "batch-embed-v1"
        assert stored.pinned is True

        ctx = client.interpret("docs", "espresso ratio", now=now)
        assert "Pinned espresso rule" in ctx.static_prefix
        assert "Structured dict espresso ratio 1:2" in ctx.dynamic_context
        assert ctx.evidence_status == "high"


def test_chunk_text_and_ingest_chunk_flag() -> None:
    long_doc = ("alpha beta gamma delta epsilon. " * 25).strip()
    chunks = chunk_text(long_doc, max_chars=120, overlap_chars=20)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)

    compiler = RuleCompiler(chunk_max_chars=120, chunk_overlap_chars=20)
    no_chunk_recs = compiler.compile_items("ns", [long_doc], chunk=False, now=_dt())
    assert len(no_chunk_recs) == 1

    with Ciac(":memory:", rule_compiler=compiler) as client:
        res = client.ingest(
            "ns",
            [IngestItem(id="doc1", search_text=long_doc)],
            chunk=True,
            now=_dt(),
        )
        assert res.chunk_count == len(chunks)
        assert len(res.inserted_ids) == len(chunks)
        assert res.inserted_ids[0] == "doc1::chunk-0"


def test_key_based_deduplication_supersedes_old_version_and_skips_unchanged() -> None:
    store = SQLiteStore(":memory:")
    t0 = _dt(0)
    t1 = _dt(5)
    t2 = _dt(10)

    with Ciac(store=store) as client:
        first = client.ingest(
            "user:1",
            [
                IngestItem(
                    id="fav-1",
                    search_text="Jay prefers espresso",
                    payload={"fact_key": "coffee", "value": "espresso"},
                    kind="memory",
                ),
                IngestItem(
                    id="triple-1",
                    search_text="Jay lives in Manila",
                    payload={"subject": "Jay", "predicate": "lives_in", "value": "Manila"},
                    kind="memory",
                ),
            ],
            now=t0,
        )
        assert first.inserted_ids == ("fav-1", "triple-1")

        # Re-ingesting identical content skips without creating new rows.
        unchanged = client.ingest(
            "user:1",
            [
                IngestItem(
                    search_text="Jay prefers espresso",
                    payload={"fact_key": "coffee", "value": "espresso"},
                    kind="memory",
                )
            ],
            now=t1,
        )
        assert unchanged.inserted_ids == ()
        assert unchanged.unchanged_ids == ("fav-1",)

        # Updating fact_key value supersedes fav-1 atomically.
        updated = client.ingest(
            "user:1",
            [
                IngestItem(
                    search_text="Jay switched to matcha",
                    payload={"fact_key": "coffee", "value": "matcha"},
                    kind="memory",
                )
            ],
            now=t2,
        )
        assert len(updated.inserted_ids) == 1
        new_id = updated.inserted_ids[0]
        assert new_id != "fav-1"
        assert updated.superseded_ids == ("fav-1",)

        new_rec = store.get_record(new_id)
        assert new_rec is not None
        assert new_rec.version == 2
        assert new_rec.supersedes_id == "fav-1"

        old_active = store.conn.execute(
            "SELECT is_active FROM records WHERE id = 'fav-1'"
        ).fetchone()[0]
        assert old_active == 0

        ctx = client.interpret("user:1", "coffee espresso matcha", now=t2)
        assert "matcha" in ctx.dynamic_context
        assert "espresso" not in ctx.dynamic_context


def test_chunking_preserves_all_triple_and_fact_key_chunks_without_self_superseding() -> None:
    compiler = RuleCompiler(chunk_max_chars=100, chunk_overlap_chars=15)
    long_guide = (
        "Part one covers espresso grind calibration and pressure. "
        "Part two covers extraction temperature and pre-infusion timing. "
        "Part three covers milk steaming microfoam texture. "
        "Part four covers daily machine backflushing and descaling."
    )
    now = _dt()

    with Ciac(":memory:", rule_compiler=compiler) as client:
        res = client.ingest(
            "docs",
            [
                IngestItem(
                    id="guide",
                    search_text=long_guide,
                    payload={"subject": "Jay", "predicate": "guide"},
                    kind="knowledge",
                )
            ],
            chunk=True,
            now=now,
        )
        assert len(res.inserted_ids) > 2
        assert res.superseded_ids == ()
        active_records = client.store.list_active_records("docs", kind="knowledge")
        assert len(active_records) == len(res.inserted_ids)
        assert all(r.payload.get("subject") == "Jay" for r in active_records)

        re_ingest = client.ingest(
            "docs",
            [
                IngestItem(
                    id="guide",
                    search_text=long_guide,
                    payload={"subject": "Jay", "predicate": "guide"},
                    kind="knowledge",
                )
            ],
            chunk=True,
            now=now + timedelta(minutes=5),
        )
        assert re_ingest.inserted_ids == ()
        assert set(re_ingest.unchanged_ids) == set(res.inserted_ids)

        ctx = client.interpret("docs", "espresso temperature milk", now=now)
        assert not any(f.kind == "conflicting" for f in ctx.trace.flags)


def test_ingest_supersedes_when_envelope_metadata_changes() -> None:
    t0 = _dt(0)
    t1 = _dt(5)
    with Ciac(":memory:") as client:
        first = client.ingest(
            "ns",
            [
                IngestItem(
                    id="promo-1",
                    search_text="Winter coffee discount active",
                    payload={"fact_key": "promo"},
                    kind="memory",
                    importance=0.4,
                    pinned=False,
                    valid_until=t0 - timedelta(minutes=1),
                )
            ],
            now=t0,
        )
        assert first.inserted_ids == ("promo-1",)

        second = client.ingest(
            "ns",
            [
                IngestItem(
                    search_text="Winter coffee discount active",
                    payload={"fact_key": "promo"},
                    kind="memory",
                    importance=0.9,
                    pinned=True,
                    valid_until=t0 + timedelta(hours=1),
                )
            ],
            now=t1,
        )
        assert len(second.inserted_ids) == 1
        assert second.superseded_ids == ("promo-1",)
        assert second.unchanged_ids == ()

        updated = client.store.get_record(second.inserted_ids[0])
        assert updated is not None
        assert updated.version == 2
        assert updated.pinned is True
        assert updated.importance == 0.9

        ctx = client.interpret("ns", "discount", now=t1)
        assert "Winter coffee discount active" in ctx.static_prefix
