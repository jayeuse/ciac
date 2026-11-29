"""Thin runtime-checkable provider and storage protocols for ciac."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from ciac.types import BufferStatus, RawBufferItem, Record

TModel = TypeVar("TModel", bound=BaseModel)


@runtime_checkable
class Embedder(Protocol):
    """Synchronous vector embedding provider."""

    @property
    def model_id(self) -> str: ...

    def embed_query(self, text: str) -> Sequence[float]: ...

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


@runtime_checkable
class AsyncEmbedder(Protocol):
    """Asynchronous vector embedding provider."""

    @property
    def model_id(self) -> str: ...

    async def embed_query(self, text: str) -> Sequence[float]: ...

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


@runtime_checkable
class CompactorLLM(Protocol):
    """Asynchronous structured-output LLM interface for write-path compaction."""

    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel | str: ...


@runtime_checkable
class Tokenizer(Protocol):
    """Token counter for exact or conservative prompt budgeting."""

    def count_tokens(self, text: str) -> int: ...


@runtime_checkable
class Interpreter(Protocol):
    """Deterministic renderer splitting static prefix and dynamic context blocks."""

    @property
    def profile(self) -> str: ...

    def format_static(
        self,
        *,
        system_rules: Sequence[str],
        pinned_records: Sequence[Record],
    ) -> str: ...

    def format_record(self, record: Record) -> str: ...

    def format_buffer_item(self, item: RawBufferItem) -> str: ...

    def join_dynamic(
        self,
        *,
        record_blocks: Sequence[tuple[str, str]],
        buffer_blocks: Sequence[str],
    ) -> str: ...


@runtime_checkable
class Store(Protocol):
    """Backend-agnostic storage contract with SQLiteStore as the built-in default."""

    def put_records(
        self,
        records: Sequence[Record],
        embeddings: Sequence[Sequence[float] | None] | None = None,
    ) -> None: ...

    def get_record(self, record_id: str) -> Record | None: ...

    def delete_record(self, record_id: str) -> bool: ...

    def get_pinned_records(self, namespace: str, *, now: datetime) -> list[Record]: ...

    def search_lexical(
        self,
        namespace: str,
        query: str,
        *,
        now: datetime,
        limit: int = 50,
    ) -> list[tuple[Record, float]]: ...

    def get_vector_candidates(
        self,
        namespace: str,
        *,
        embedding_model: str,
        now: datetime,
    ) -> list[tuple[Record, NDArray[np.float32]]]: ...

    def list_mismatched_embedding_records(
        self,
        namespace: str,
        *,
        embedding_model: str,
        now: datetime,
    ) -> list[Record]: ...

    def append_raw_buffer(self, item: RawBufferItem) -> None: ...

    def get_pending_buffer(
        self,
        namespace: str,
        *,
        limit: int = 10,
    ) -> list[RawBufferItem]: ...

    def mark_buffer_status(
        self,
        item_id: str,
        status: BufferStatus,
        *,
        compacted_at: datetime | None = None,
    ) -> None: ...

    def list_active_records(
        self,
        namespace: str,
        *,
        kind: str | None = None,
        now: datetime | None = None,
    ) -> list[Record]: ...

    def update_embeddings(
        self,
        updates: Sequence[tuple[str, Sequence[float]]],
        *,
        embedding_model: str,
    ) -> int: ...

    def close(self) -> None: ...
