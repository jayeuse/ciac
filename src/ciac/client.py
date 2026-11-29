"""High-level Ciac client wrapping a Store and optional Embedder."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, TypeGuard

import numpy as np

from ciac.compilers import LLMCompiler, RuleCompiler, extract_record_key
from ciac.interpreter import CompactInterpreter
from ciac.protocols import AsyncEmbedder, CompactorLLM, Embedder, Interpreter, Store, Tokenizer
from ciac.retrieval import compute_cosine_scores, normalize_utc, run_interpret_pipeline
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import (
    CompileResult,
    ContextFlag,
    IngestItem,
    IngestResult,
    InterpretPolicy,
    InterpretResult,
    RawBufferItem,
    RebuildResult,
    Record,
)


def _is_async_embedder(embedder: Embedder | AsyncEmbedder | None) -> TypeGuard[AsyncEmbedder]:
    return embedder is not None and inspect.iscoroutinefunction(
        getattr(embedder, "embed_documents", None)
    )


def _is_sync_embedder(embedder: Embedder | AsyncEmbedder | None) -> TypeGuard[Embedder]:
    return embedder is not None and not _is_async_embedder(embedder)


def _optional_utc(dt: datetime | None) -> datetime | None:
    return normalize_utc(dt) if dt is not None else None


def _record_matches_existing(existing: Record, incoming: Record) -> bool:
    return (
        existing.search_text == incoming.search_text
        and existing.payload == incoming.payload
        and existing.importance == incoming.importance
        and existing.pinned == incoming.pinned
        and existing.source_type == incoming.source_type
        and existing.source_id == incoming.source_id
        and _optional_utc(existing.valid_from) == _optional_utc(incoming.valid_from)
        and _optional_utc(existing.valid_until) == _optional_utc(incoming.valid_until)
    )


class Ciac:
    """Client entry point for ciac memory storage and deterministic context interpretation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        store: Store | None = None,
        embedder: Embedder | AsyncEmbedder | None = None,
        compactor: CompactorLLM | None = None,
        tokenizer: Tokenizer | None = None,
        interpreter: Interpreter | None = None,
        policy: InterpretPolicy | None = None,
        rule_compiler: RuleCompiler | None = None,
        llm_compiler: LLMCompiler | None = None,
    ) -> None:
        self.store: Store = store if store is not None else SQLiteStore(db_path)
        self.embedder: Embedder | AsyncEmbedder | None = embedder
        self.compactor = compactor
        self.tokenizer: Tokenizer = tokenizer if tokenizer is not None else ConservativeTokenizer()
        self.interpreter: Interpreter = (
            interpreter if interpreter is not None else CompactInterpreter()
        )
        self.policy: InterpretPolicy = policy if policy is not None else InterpretPolicy()
        self.rule_compiler: RuleCompiler = (
            rule_compiler if rule_compiler is not None else RuleCompiler()
        )
        self.llm_compiler: LLMCompiler = (
            llm_compiler if llm_compiler is not None else LLMCompiler()
        )

    def ingest(
        self,
        namespace: str,
        items: Sequence[IngestItem | str | Mapping[str, Any]],
        *,
        kind: str = "knowledge",
        chunk: bool = False,
        deduplicate: bool = True,
        now: datetime | None = None,
    ) -> IngestResult:
        """Deterministically ingest knowledge chunks or structured events with zero LLM calls."""
        now_dt = normalize_utc(now)
        compiled = self.rule_compiler.compile_items(
            namespace,
            items,
            default_kind=kind,
            chunk=chunk,
            now=now_dt,
        )
        chunk_count = len(compiled)
        if not compiled:
            return IngestResult(
                inserted_ids=(),
                superseded_ids=(),
                unchanged_ids=(),
                chunk_count=0,
            )

        active_by_key: dict[tuple[str, tuple[str, ...]], Record] = {}
        if deduplicate:
            for active in self.store.list_active_records(namespace):
                key = extract_record_key(active.payload)
                if key is not None:
                    active_by_key[(active.kind, key)] = active

        to_write: list[Record] = []
        superseded_ids: list[str] = []
        unchanged_ids: list[str] = []

        for rec in compiled:
            key = extract_record_key(rec.payload) if deduplicate else None
            if key is not None and (rec.kind, key) in active_by_key:
                existing = active_by_key[(rec.kind, key)]
                if _record_matches_existing(existing, rec):
                    unchanged_ids.append(existing.id)
                    continue
                new_id = str(uuid.uuid4()) if rec.id == existing.id else rec.id
                rec = replace(
                    rec,
                    id=new_id,
                    version=existing.version + 1,
                    supersedes_id=existing.id,
                    created_at=now_dt,
                    updated_at=now_dt,
                )
                superseded_ids.append(existing.id)
                active_by_key[(rec.kind, key)] = rec
            elif key is not None:
                active_by_key[(rec.kind, key)] = rec
            to_write.append(rec)

        embeddings: Sequence[Sequence[float] | None] | None = None
        if to_write and self.embedder is not None:
            if not _is_sync_embedder(self.embedder):
                raise ValueError("ingest() requires a synchronous Embedder.")
            model_id = self.embedder.model_id
            vectors = self.embedder.embed_documents([r.search_text for r in to_write])
            to_write = [replace(r, embedding_model=model_id) for r in to_write]
            embeddings = list(vectors)

        if to_write:
            self.store.put_records(to_write, embeddings=embeddings)

        return IngestResult(
            inserted_ids=tuple(r.id for r in to_write),
            superseded_ids=tuple(superseded_ids),
            unchanged_ids=tuple(unchanged_ids),
            chunk_count=chunk_count,
        )

    def buffer(
        self,
        namespace: str,
        raw_input: str,
        *,
        kind: str = "memory",
        metadata: Mapping[str, Any] | None = None,
        source_type: str = "raw",
        source_id: str = "",
        now: datetime | None = None,
    ) -> RawBufferItem:
        """Synchronously append raw input to raw_buffer for immediate read visibility."""
        now_dt = normalize_utc(now)
        item = RawBufferItem(
            id=str(uuid.uuid4()),
            namespace=namespace,
            kind=kind,
            content=raw_input,
            metadata=dict(metadata) if metadata is not None else {},
            source_type=source_type,
            source_id=source_id,
            status="pending",
            created_at=now_dt,
            compacted_at=None,
        )
        self.store.append_raw_buffer(item)
        return item

    async def _embed_records_async(
        self, records: Sequence[Record]
    ) -> tuple[list[Record], Sequence[Sequence[float] | None] | None]:
        if not records or self.embedder is None:
            return list(records), None
        texts = [r.search_text for r in records]
        model_id = self.embedder.model_id
        if _is_async_embedder(self.embedder):
            vectors = await self.embedder.embed_documents(texts)
        else:
            assert _is_sync_embedder(self.embedder)
            vectors = await asyncio.to_thread(self.embedder.embed_documents, texts)
        updated = [replace(r, embedding_model=model_id) for r in records]
        return updated, list(vectors)

    async def compile(
        self,
        namespace: str,
        raw_input: str | Sequence[str] | None = None,
        *,
        kind: str = "memory",
        metadata: Mapping[str, Any] | None = None,
        source_type: str = "chat",
        source_id: str = "",
        compactor: CompactorLLM | None = None,
        fallback_on_error: bool = True,
        now: datetime | None = None,
    ) -> CompileResult:
        """Asynchronously compact raw_buffer items via CompactorLLM with fallback."""
        active_compactor = compactor if compactor is not None else self.compactor
        if active_compactor is None:
            raise ValueError("compile() requires a CompactorLLM.")

        now_dt = normalize_utc(now)
        if raw_input is not None:
            raw_list = [raw_input] if isinstance(raw_input, str) else list(raw_input)
            for text in raw_list:
                if text.strip():
                    self.buffer(
                        namespace,
                        text,
                        kind=kind,
                        metadata=metadata,
                        source_type=source_type,
                        source_id=source_id,
                        now=now_dt,
                    )

        pending_items = self.store.get_pending_buffer(namespace, limit=50)
        if not pending_items:
            return CompileResult(
                buffer_item_ids=(),
                added_ids=(),
                updated_ids=(),
                superseded_ids=(),
                ignored_count=0,
                fallback_record_ids=(),
                status="empty",
                error=None,
            )

        buffer_ids = tuple(item.id for item in pending_items)
        existing_records = self.store.list_active_records(namespace, kind=kind)
        active_by_id = {rec.id: rec for rec in existing_records}

        try:
            ops = await self.llm_compiler.compact(
                compactor=active_compactor,
                existing_records=existing_records,
                buffer_items=pending_items,
            )

            to_write: list[Record] = []
            added_ids: list[str] = []
            updated_ids: list[str] = []
            superseded_ids: list[str] = []
            ignored_count = 0

            for op in ops:
                if op.op == "IGNORE":
                    ignored_count += 1
                    continue

                op_kind = op.kind if op.kind is not None else kind
                search_text = (op.search_text or "").strip()
                payload = dict(op.payload)

                if op.op == "UPDATE" and op.target_id in active_by_id:
                    target = active_by_id[op.target_id]
                    new_rec = Record(
                        id=str(uuid.uuid4()),
                        namespace=namespace,
                        kind=op_kind,
                        search_text=search_text,
                        payload=payload,
                        importance=op.importance,
                        pinned=target.pinned,
                        version=target.version + 1,
                        supersedes_id=target.id,
                        source_type=source_type,
                        source_id=source_id,
                        created_at=now_dt,
                        updated_at=now_dt,
                    )
                    del active_by_id[target.id]
                    active_by_id[new_rec.id] = new_rec
                    to_write.append(new_rec)
                    updated_ids.append(new_rec.id)
                    superseded_ids.append(target.id)
                else:
                    # ADD (or UPDATE with invalid/missing/cross-namespace target_id)
                    new_rec = Record(
                        id=str(uuid.uuid4()),
                        namespace=namespace,
                        kind=op_kind,
                        search_text=search_text,
                        payload=payload,
                        importance=op.importance,
                        version=1,
                        supersedes_id=None,
                        source_type=source_type,
                        source_id=source_id,
                        created_at=now_dt,
                        updated_at=now_dt,
                    )
                    active_by_id[new_rec.id] = new_rec
                    to_write.append(new_rec)
                    added_ids.append(new_rec.id)

            to_write, embeddings = await self._embed_records_async(to_write)
            if to_write:
                self.store.put_records(to_write, embeddings=embeddings)

            for item in pending_items:
                self.store.mark_buffer_status(item.id, "compacted", compacted_at=now_dt)

            return CompileResult(
                buffer_item_ids=buffer_ids,
                added_ids=tuple(added_ids),
                updated_ids=tuple(updated_ids),
                superseded_ids=tuple(superseded_ids),
                ignored_count=ignored_count,
                fallback_record_ids=(),
                status="compacted",
                error=None,
            )
        except Exception as exc:
            fallback_ids: list[str] = []
            if fallback_on_error:
                fallback_records = [
                    Record(
                        id=str(uuid.uuid4()),
                        namespace=namespace,
                        kind=item.kind,
                        search_text=item.content,
                        payload=dict(item.metadata),
                        importance=0.2,
                        source_type="raw_fallback",
                        source_id=item.id,
                        created_at=item.created_at,
                        updated_at=now_dt,
                    )
                    for item in pending_items
                    if item.content.strip()
                ]
                fallback_embeddings: Sequence[Sequence[float] | None] | None = None
                try:
                    fallback_records, fallback_embeddings = await self._embed_records_async(
                        fallback_records
                    )
                except Exception:
                    fallback_embeddings = None
                if fallback_records:
                    self.store.put_records(fallback_records, embeddings=fallback_embeddings)
                    fallback_ids = [r.id for r in fallback_records]

            for item in pending_items:
                self.store.mark_buffer_status(item.id, "failed")

            return CompileResult(
                buffer_item_ids=buffer_ids,
                added_ids=(),
                updated_ids=(),
                superseded_ids=(),
                ignored_count=0,
                fallback_record_ids=tuple(fallback_ids),
                status="fallback" if fallback_on_error else "failed",
                error=str(exc),
            )

    def rebuild_embeddings(
        self,
        namespace: str,
        *,
        batch_size: int = 64,
        only_mismatched: bool = False,
        embedder: Embedder | None = None,
    ) -> RebuildResult:
        """Re-embed active records in `namespace` in batches without LLM compaction."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        candidate = embedder if embedder is not None else self.embedder
        if not _is_sync_embedder(candidate):
            raise ValueError("rebuild_embeddings() requires a synchronous Embedder.")

        active_records = self.store.list_active_records(namespace)
        if only_mismatched:
            targets = [r for r in active_records if r.embedding_model != candidate.model_id]
        else:
            targets = list(active_records)

        skipped_count = len(active_records) - len(targets)
        updated_count = 0
        for start in range(0, len(targets), batch_size):
            batch = targets[start : start + batch_size]
            vectors = candidate.embed_documents([r.search_text for r in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedder returned mismatched vector count.")
            updates = [
                (rec.id, vec) for rec, vec in zip(batch, vectors, strict=True)
            ]
            updated_count += self.store.update_embeddings(
                updates, embedding_model=candidate.model_id
            )

        return RebuildResult(
            namespace=namespace,
            embedding_model=candidate.model_id,
            updated_count=updated_count,
            skipped_count=skipped_count,
        )

    def interpret(
        self,
        namespace: str,
        query: str,
        *,
        context_budget: int = 600,
        full_prompt_budget: int | None = None,
        system_rules: Sequence[str] = (),
        policy: InterpretPolicy | None = None,
        now: datetime | None = None,
    ) -> InterpretResult:
        """Deterministically retrieve, gate, budget, and render KV-cache-ordered context."""
        start_time = time.perf_counter()
        now_dt = normalize_utc(now)
        active_policy = policy if policy is not None else self.policy

        pinned_records = self.store.get_pinned_records(namespace, now=now_dt)
        lexical_hits = self.store.search_lexical(namespace, query, now=now_dt, limit=50)

        candidates_by_id: dict[str, Record] = {}
        lexical_scores: dict[str, float] = {}
        for rec, bm25_score in lexical_hits:
            candidates_by_id[rec.id] = rec
            lexical_scores[rec.id] = bm25_score

        cosine_scores: dict[str, float] = {}
        pre_flags: list[ContextFlag] = []
        sync_embedder = self.embedder if _is_sync_embedder(self.embedder) else None
        if sync_embedder is not None:
            query_vec = np.asarray(sync_embedder.embed_query(query), dtype=np.float32)
            vector_candidates = self.store.get_vector_candidates(
                namespace, embedding_model=sync_embedder.model_id, now=now_dt
            )
            vec_pairs = []
            for rec, vec in vector_candidates:
                candidates_by_id.setdefault(rec.id, rec)
                vec_pairs.append((rec.id, vec))
            cosine_scores = compute_cosine_scores(query_vec, vec_pairs)

            mismatched = self.store.list_mismatched_embedding_records(
                namespace, embedding_model=sync_embedder.model_id, now=now_dt
            )
            if mismatched:
                pre_flags.append(
                    ContextFlag(
                        kind="embedding_mismatch",
                        record_ids=tuple(r.id for r in mismatched),
                        detail=(
                            f"{len(mismatched)} active record(s) use a different "
                            f"embedding_model than {sync_embedder.model_id!r}"
                        ),
                    )
                )

        buffer_items = (
            self.store.get_pending_buffer(namespace, limit=active_policy.max_buffer_items)
            if active_policy.include_raw_buffer
            else []
        )

        return run_interpret_pipeline(
            query=query,
            namespace=namespace,
            now_dt=now_dt,
            pinned_records=pinned_records,
            dynamic_candidates=list(candidates_by_id.values()),
            lexical_scores=lexical_scores,
            cosine_scores=cosine_scores,
            pre_dropped=(),
            pre_flags=pre_flags,
            buffer_items=buffer_items,
            system_rules=system_rules,
            context_budget=context_budget,
            full_prompt_budget=full_prompt_budget,
            policy=active_policy,
            tokenizer=self.tokenizer,
            interpreter=self.interpreter,
            start_time=start_time,
            has_embedder=sync_embedder is not None,
        )

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Ciac:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
