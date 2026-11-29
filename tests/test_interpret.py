"""End-to-end tests for Ciac.interpret, token budgeting, KV-cache, and custom Store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from ciac.client import Ciac
from ciac.interpreter import CompactInterpreter, VerboseInterpreter
from ciac.protocols import Embedder, Interpreter, Store, Tokenizer
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import BufferStatus, InterpretPolicy, RawBufferItem, Record


def _dt(offset_seconds: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_seconds)


class _FakeEmbedder:
    def __init__(self, model_id: str = "fake-embed-v1") -> None:
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_query(self, text: str) -> Sequence[float]:
        lowered = text.lower()
        if "espresso" in lowered:
            return [1.0, 0.0]
        if "gpu" in lowered:
            return [0.0, 1.0]
        return [0.7, 0.7]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [self.embed_query(t) for t in texts]


class _WordTokenizer:
    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(text.split())


def test_conservative_tokenizer_behavior() -> None:
    tok = ConservativeTokenizer()
    assert isinstance(tok, Tokenizer)
    assert tok.count_tokens("") == 0
    assert tok.count_tokens("hello world") >= 3


def test_static_prefix_is_byte_identical_across_turns_and_queries() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="pin1",
                namespace="chat",
                kind="rule",
                search_text="Always answer concisely",
                pinned=True,
                created_at=now,
            ),
            Record(
                id="dyn1",
                namespace="chat",
                kind="memory",
                search_text="Jay drinks espresso",
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
            Record(
                id="dyn2",
                namespace="chat",
                kind="knowledge",
                search_text="Apple M5 GPU specs",
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
        ],
        embeddings=[None, [1.0, 0.0], [0.0, 1.0]],
    )

    with Ciac(store=store, embedder=_FakeEmbedder()) as client:
        res1 = client.interpret(
            "chat",
            "What espresso does Jay drink?",
            system_rules=("Never invent facts.", "Use UTC timestamps."),
            now=now,
        )
        res2 = client.interpret(
            "chat",
            "Tell me about GPU specs",
            system_rules=("Never invent facts.", "Use UTC timestamps."),
            now=now,
        )

        assert res1.static_prefix == res2.static_prefix
        assert "Always answer concisely" in res1.static_prefix
        assert "Always answer concisely" not in res1.dynamic_context
        assert "espresso" in res1.dynamic_context
        assert "GPU" in res2.dynamic_context
        assert res1.trace.elapsed_ms >= 0.0


def test_strict_token_budget_drops_lowest_ranked_candidates() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="r_high",
                namespace="chat",
                kind="memory",
                search_text="espresso short note",
                importance=0.9,
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
            Record(
                id="r_low",
                namespace="chat",
                kind="memory",
                search_text="espresso secondary very long note with many extra words included here",
                importance=0.2,
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
        ],
        embeddings=[[1.0, 0.0], [0.8, 0.2]],
    )
    tok = _WordTokenizer()

    with Ciac(store=store, embedder=_FakeEmbedder(), tokenizer=tok) as client:
        result = client.interpret(
            "chat",
            "espresso",
            context_budget=7,
            full_prompt_budget=20,
            system_rules=("Be concise.",),
            now=now,
        )

        assert result.trace.dynamic_tokens <= 7
        assert result.trace.total_tokens <= 20
        assert [m.record_id for m in result.trace.matched if m.included] == ["r_high"]
        assert any(
            d.record_id == "r_low" and d.reason == "budget_exceeded" for d in result.trace.dropped
        )


def test_raw_buffer_renders_when_pending_and_disappears_when_compacted() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.append_raw_buffer(
        RawBufferItem(
            id="buf1",
            namespace="chat",
            kind="memory",
            content="User: I switched to decaf today",
            metadata={},
            source_type="discord",
            source_id="m1",
            status="pending",
            created_at=now,
        )
    )

    with Ciac(store=store) as client:
        before = client.interpret("chat", "decaf", now=now)
        assert "switched to decaf" in before.dynamic_context
        assert before.trace.buffer_item_ids == ("buf1",)

        store.mark_buffer_status("buf1", "compacted", compacted_at=now + timedelta(seconds=10))
        after = client.interpret("chat", "decaf", now=now)
        assert "switched to decaf" not in after.dynamic_context
        assert after.trace.buffer_item_ids == ()


def test_embedding_mismatch_emits_flag_and_falls_back_to_lexical() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="stale_vec",
                namespace="chat",
                kind="knowledge",
                search_text="espresso extraction temperature 93C",
                embedding_model="legacy-embed-v0",
                created_at=now,
            )
        ],
        embeddings=[[0.0, 1.0]],  # would mismatch if used, but model differs
    )

    with Ciac(store=store, embedder=_FakeEmbedder("new-embed-v2")) as client:
        res = client.interpret("chat", "espresso extraction", now=now)
        assert "93C" in res.dynamic_context
        assert any(
            f.kind == "embedding_mismatch" and "stale_vec" in f.record_ids
            for f in res.trace.flags
        )


def test_lexical_only_mode_with_no_embedder() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="r1",
                namespace="ns",
                kind="knowledge",
                search_text="SQLite FTS5 supports porter stemming",
                created_at=now,
            )
        ]
    )

    with Ciac(store=store, embedder=None) as client:
        res = client.interpret("ns", "FTS5 stemming", now=now)
        assert res.evidence_status == "high"
        assert "porter stemming" in res.dynamic_context


def test_custom_store_plugin_and_verbose_interpreter() -> None:
    class _InMemoryCustomStore:
        def __init__(self, rec: Record) -> None:
            self.rec = rec
            self.closed = False

        def put_records(
            self,
            records: Sequence[Record],
            embeddings: Sequence[Sequence[float] | None] | None = None,
        ) -> None:
            pass

        def get_record(self, record_id: str) -> Record | None:
            return self.rec if record_id == self.rec.id else None

        def delete_record(self, record_id: str) -> bool:
            return False

        def get_pinned_records(self, namespace: str, *, now: datetime) -> list[Record]:
            return []

        def search_lexical(
            self,
            namespace: str,
            query: str,
            *,
            now: datetime,
            limit: int = 50,
        ) -> list[tuple[Record, float]]:
            return [(self.rec, 2.5)] if namespace == self.rec.namespace else []

        def get_vector_candidates(
            self,
            namespace: str,
            *,
            embedding_model: str,
            now: datetime,
        ) -> list[tuple[Record, NDArray[np.float32]]]:
            return []

        def list_mismatched_embedding_records(
            self,
            namespace: str,
            *,
            embedding_model: str,
            now: datetime,
        ) -> list[Record]:
            return []

        def append_raw_buffer(self, item: RawBufferItem) -> None:
            pass

        def get_pending_buffer(self, namespace: str, *, limit: int = 10) -> list[RawBufferItem]:
            return []

        def mark_buffer_status(
            self,
            item_id: str,
            status: BufferStatus,
            *,
            compacted_at: datetime | None = None,
        ) -> None:
            pass

        def list_active_records(
            self,
            namespace: str,
            *,
            kind: str | None = None,
            now: datetime | None = None,
        ) -> list[Record]:
            if namespace != self.rec.namespace:
                return []
            if kind is not None and self.rec.kind != kind:
                return []
            return [self.rec]

        def update_embeddings(
            self,
            updates: Sequence[tuple[str, Sequence[float]]],
            *,
            embedding_model: str,
        ) -> int:
            return 0

        def close(self) -> None:
            self.closed = True

    now = _dt()
    rec = Record(
        id="ext1",
        namespace="pg",
        kind="knowledge",
        search_text="External Postgres adapter record",
        created_at=now,
    )
    custom_store = _InMemoryCustomStore(rec)
    assert isinstance(custom_store, Store)
    assert isinstance(CompactInterpreter(), Interpreter)
    verbose = VerboseInterpreter()
    assert isinstance(verbose, Interpreter)
    assert isinstance(_FakeEmbedder(), Embedder)

    with Ciac(store=custom_store, interpreter=verbose) as client:
        res = client.interpret("pg", "Postgres", now=now)
        assert res.trace.profile == "verbose"
        assert "## Retrieved Context" in res.dynamic_context
        assert "External Postgres adapter record" in res.dynamic_context
    assert custom_store.closed is True


def test_buffer_budget_priority_prevents_starvation_by_records() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="r1",
                namespace="chat",
                kind="memory",
                search_text="espresso morning preference one",
                importance=0.9,
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
            Record(
                id="r2",
                namespace="chat",
                kind="memory",
                search_text="espresso older secondary long historical note with extra tokens",
                importance=0.8,
                embedding_model="fake-embed-v1",
                created_at=now,
            ),
        ],
        embeddings=[[1.0, 0.0], [0.95, 0.05]],
    )
    store.append_raw_buffer(
        RawBufferItem(
            id="buf_recent",
            namespace="chat",
            kind="memory",
            content="Switched to decaf today",
            metadata={},
            source_type="chat",
            source_id="turn-9",
            status="pending",
            created_at=now,
        )
    )
    policy = InterpretPolicy(buffer_budget_ratio=0.5, min_buffer_tokens=6)

    with Ciac(
        store=store,
        embedder=_FakeEmbedder(),
        tokenizer=_WordTokenizer(),
        policy=policy,
    ) as client:
        res = client.interpret("chat", "espresso", context_budget=16, now=now)
        assert res.trace.dynamic_tokens <= 16
        assert res.trace.buffer_item_ids == ("buf_recent",)
        assert "Switched to decaf today" in res.dynamic_context
        assert "r1" in [m.record_id for m in res.trace.matched if m.included]
        assert any(d.record_id == "r2" and d.reason == "budget_exceeded" for d in res.trace.dropped)
