"""Tests for short-term raw_buffer, async LLMCompiler, and Ciac.compile()."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TypeVar

from pydantic import BaseModel

from ciac.client import Ciac
from ciac.compilers import LLMCompiler
from ciac.schemas import CompactionOp, CompactionPlan
from ciac.store import SQLiteStore
from ciac.types import Record

TModel = TypeVar("TModel", bound=BaseModel)


def _dt(offset_minutes: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=offset_minutes)


class _ScriptedCompactor:
    def __init__(self, output: BaseModel | str | Exception) -> None:
        self.output = output
        self.calls: list[dict[str, str]] = []

    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel | str:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if isinstance(self.output, Exception):
            raise self.output
        return self.output  # type: ignore[return-value]


class _SyncEmbedder:
    @property
    def model_id(self) -> str:
        return "sync-m1"

    def embed_query(self, text: str) -> Sequence[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0] for _ in texts]


class _AsyncEmbedder:
    @property
    def model_id(self) -> str:
        return "async-m1"

    async def embed_query(self, text: str) -> Sequence[float]:
        return [1.0, 0.0]

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_buffer_is_immediately_visible_then_compacted_via_add_update_ignore() -> None:
    store = SQLiteStore(":memory:")
    t0 = _dt(0)
    t1 = _dt(5)
    store.put_records(
        [
            Record(
                id="old-coffee",
                namespace="chat",
                kind="memory",
                search_text="Jay drinks espresso",
                payload={"fact_key": "coffee", "value": "espresso"},
                embedding_model="sync-m1",
                created_at=t0,
                updated_at=t0,
            )
        ],
        embeddings=[[1.0, 0.0]],
    )

    compactor = _ScriptedCompactor(
        CompactionPlan(
            ops=[
                CompactionOp(
                    op="UPDATE",
                    target_id="old-coffee",
                    search_text="Jay switched to matcha",
                    payload={"fact_key": "coffee", "value": "matcha"},
                    importance=0.9,
                ),
                CompactionOp(
                    op="ADD",
                    search_text="Jay uses Apple M5 laptop",
                    payload={"fact_key": "device", "value": "Apple M5"},
                    importance=0.8,
                ),
                CompactionOp(op="IGNORE", reason="greeting"),
            ]
        )
    )

    with Ciac(store=store, embedder=_SyncEmbedder(), compactor=compactor) as client:
        buf = client.buffer("chat", "Hi! I switched to matcha on my Apple M5.", now=t1)
        before = client.interpret("chat", "matcha", now=t1)
        assert buf.id in before.trace.buffer_item_ids
        assert "switched to matcha" in before.dynamic_context

        res = asyncio.run(client.compile("chat", now=t1))
        assert res.status == "compacted"
        assert res.buffer_item_ids == (buf.id,)
        assert len(res.updated_ids) == 1
        assert len(res.added_ids) == 1
        assert res.superseded_ids == ("old-coffee",)
        assert res.ignored_count == 1
        assert res.fallback_record_ids == ()

        assert store.get_pending_buffer("chat") == []
        old_active = store.conn.execute(
            "SELECT is_active FROM records WHERE id = 'old-coffee'"
        ).fetchone()[0]
        assert old_active == 0

        after = client.interpret("chat", "coffee matcha", now=t1)
        assert after.trace.buffer_item_ids == ()
        assert "matcha" in after.dynamic_context
        assert "espresso" not in after.dynamic_context


def test_compile_accepts_fenced_json_and_downgrades_invalid_update_target_to_add() -> None:
    store = SQLiteStore(":memory:")
    now = _dt()
    store.put_records(
        [
            Record(
                id="other-ns-rec",
                namespace="other_user",
                kind="memory",
                search_text="Other user secret",
                created_at=now,
            )
        ]
    )
    fenced = """```json
    {
      "ops": [
        {
          "op": "UPDATE",
          "target_id": "other-ns-rec",
          "search_text": "Jay prefers dark roast",
          "importance": 0.7
        }
      ]
    }
    ```"""
    compactor = _ScriptedCompactor(fenced)

    with Ciac(store=store, embedder=_AsyncEmbedder(), compactor=compactor) as client:
        res = asyncio.run(client.compile("jay", "I prefer dark roast", now=now))
        assert res.status == "compacted"
        assert len(res.added_ids) == 1
        assert res.updated_ids == ()
        assert res.superseded_ids == ()

        other_active = store.conn.execute(
            "SELECT is_active FROM records WHERE id = 'other-ns-rec'"
        ).fetchone()[0]
        assert other_active == 1

        added = store.get_record(res.added_ids[0])
        assert added is not None
        assert added.namespace == "jay"
        assert added.embedding_model == "async-m1"


def test_compile_supports_custom_consumer_pydantic_schema() -> None:
    class _CustomFact(BaseModel):
        fact: str

    class _CustomOutput(BaseModel):
        facts: list[_CustomFact]

    compiler = LLMCompiler(
        response_model=_CustomOutput,
        to_ops=lambda out: [CompactionOp(op="ADD", search_text=f.fact) for f in out.facts],
    )
    compactor = _ScriptedCompactor(_CustomOutput(facts=[_CustomFact(fact="Jay likes Neovim")]))

    with Ciac(":memory:", compactor=compactor, llm_compiler=compiler) as client:
        res = asyncio.run(client.compile("dev", "I code in Neovim", now=_dt()))
        assert res.status == "compacted"
        assert len(res.added_ids) == 1
        ctx = client.interpret("dev", "Neovim", now=_dt())
        assert "Neovim" in ctx.dynamic_context


def test_compile_fallback_on_validation_and_timeout_preserves_data_without_duplication() -> None:
    now = _dt()
    bad_json_compactor = _ScriptedCompactor('{"ops": [{"op": "UPDATE", "search_text": "no id"}]}')
    with Ciac(":memory:", compactor=bad_json_compactor) as client:
        res = asyncio.run(
            client.compile(
                "chat", "Remember my locker pin is 4242", fallback_on_error=True, now=now
            )
        )
        assert res.status == "fallback"
        assert len(res.fallback_record_ids) == 1
        assert res.error is not None
        assert client.store.get_pending_buffer("chat") == []

        rec = client.store.get_record(res.fallback_record_ids[0])
        assert rec is not None
        assert rec.source_type == "raw_fallback"
        assert rec.importance == 0.2

        ctx = client.interpret("chat", "locker pin", now=now)
        assert "4242" in ctx.dynamic_context
        assert ctx.trace.buffer_item_ids == ()

    timeout_compactor = _ScriptedCompactor(TimeoutError("LLM timed out"))
    with Ciac(":memory:", compactor=timeout_compactor) as client:
        failed_res = asyncio.run(
            client.compile("chat", "Do not lose this", fallback_on_error=False, now=now)
        )
        assert failed_res.status == "failed"
        assert failed_res.fallback_record_ids == ()
        assert client.store.get_pending_buffer("chat") == []
        assert client.store.list_active_records("chat") == []
