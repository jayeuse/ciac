"""High-level Ciac client wrapping a Store and optional Embedder."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from types import TracebackType

import numpy as np

from ciac.interpreter import CompactInterpreter
from ciac.protocols import Embedder, Interpreter, Store, Tokenizer
from ciac.retrieval import compute_cosine_scores, normalize_utc, run_interpret_pipeline
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import ContextFlag, InterpretPolicy, InterpretResult, Record


class Ciac:
    """Client entry point for ciac memory storage and deterministic context interpretation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        store: Store | None = None,
        embedder: Embedder | None = None,
        tokenizer: Tokenizer | None = None,
        interpreter: Interpreter | None = None,
        policy: InterpretPolicy | None = None,
    ) -> None:
        self.store: Store = store if store is not None else SQLiteStore(db_path)
        self.embedder = embedder
        self.tokenizer: Tokenizer = tokenizer if tokenizer is not None else ConservativeTokenizer()
        self.interpreter: Interpreter = (
            interpreter if interpreter is not None else CompactInterpreter()
        )
        self.policy: InterpretPolicy = policy if policy is not None else InterpretPolicy()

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
        if self.embedder is not None:
            query_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
            vector_candidates = self.store.get_vector_candidates(
                namespace, embedding_model=self.embedder.model_id, now=now_dt
            )
            vec_pairs = []
            for rec, vec in vector_candidates:
                candidates_by_id.setdefault(rec.id, rec)
                vec_pairs.append((rec.id, vec))
            cosine_scores = compute_cosine_scores(query_vec, vec_pairs)

            mismatched = self.store.list_mismatched_embedding_records(
                namespace, embedding_model=self.embedder.model_id, now=now_dt
            )
            if mismatched:
                pre_flags.append(
                    ContextFlag(
                        kind="embedding_mismatch",
                        record_ids=tuple(r.id for r in mismatched),
                        detail=(
                            f"{len(mismatched)} active record(s) use a different "
                            f"embedding_model than {self.embedder.model_id!r}"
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
            has_embedder=self.embedder is not None,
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
