"""High-level Ciac client wrapping a Store and optional Embedder."""

from __future__ import annotations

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

from ciac.compilers import RuleCompiler, extract_record_key
from ciac.interpreter import CompactInterpreter
from ciac.protocols import AsyncEmbedder, CompactorLLM, Embedder, Interpreter, Store, Tokenizer
from ciac.retrieval import compute_cosine_scores, normalize_utc, run_interpret_pipeline
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import (
    ContextFlag,
    IngestItem,
    IngestResult,
    InterpretPolicy,
    InterpretResult,
    Record,
)


def _is_async_embedder(embedder: Embedder | AsyncEmbedder | None) -> TypeGuard[AsyncEmbedder]:
    return embedder is not None and inspect.iscoroutinefunction(
        getattr(embedder, "embed_documents", None)
    )


def _is_sync_embedder(embedder: Embedder | AsyncEmbedder | None) -> TypeGuard[Embedder]:
    return embedder is not None and not _is_async_embedder(embedder)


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
                if existing.search_text == rec.search_text and existing.payload == rec.payload:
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
