"""Hybrid RRF retrieval, relevance gating, budgeting, and trace assembly."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from ciac.interpreter import CompactInterpreter
from ciac.protocols import Interpreter, Tokenizer
from ciac.store import _STOPWORDS
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import (
    ContextFlag,
    DroppedItem,
    EvidenceStatus,
    InterpretPolicy,
    InterpretResult,
    InterpretTrace,
    MatchedItem,
    RawBufferItem,
    Record,
)

_WORD_RE = re.compile(r"[0-9A-Za-z_]+")


def normalize_utc(dt: datetime | None) -> datetime:
    """Return a UTC-aware datetime, defaulting to current UTC time."""
    if dt is None:
        return datetime.now(UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def compute_cosine_scores(
    query_vec: NDArray[np.float32],
    candidates: Sequence[tuple[str, NDArray[np.float32]]],
) -> dict[str, float]:
    """Compute vectorized float32 cosine similarity with zero-norm and shape guards."""
    if query_vec.ndim != 1 or query_vec.size == 0 or not candidates:
        return {}
    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return {rec_id: 0.0 for rec_id, _ in candidates}

    scores: dict[str, float] = {}
    matching_ids: list[str] = []
    matching_vecs: list[NDArray[np.float32]] = []
    for rec_id, vec in candidates:
        if vec.shape != query_vec.shape:
            scores[rec_id] = 0.0
            continue
        matching_ids.append(rec_id)
        matching_vecs.append(vec)

    if matching_vecs:
        matrix = np.stack(matching_vecs).astype(np.float32, copy=False)
        dots = matrix @ query_vec
        norms = np.linalg.norm(matrix, axis=1)
        for rec_id, dot_val, vec_norm in zip(matching_ids, dots, norms, strict=True):
            if vec_norm == 0.0:
                scores[rec_id] = 0.0
            else:
                scores[rec_id] = float(dot_val / (vec_norm * q_norm))
    return scores


def _query_terms(text: str) -> list[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if not tokens:
        return []
    deduped = list(dict.fromkeys(tokens))
    content = [t for t in deduped if t not in _STOPWORDS]
    return content if content else deduped


def _stateless_lexical_scores(query: str, records: Sequence[Record]) -> dict[str, float]:
    terms = _query_terms(query)
    if not terms:
        return {}
    term_set = set(terms)
    scores: dict[str, float] = {}
    for rec in records:
        doc_tokens = [t.lower() for t in _WORD_RE.findall(rec.search_text)]
        if not doc_tokens:
            continue
        overlap = len(term_set.intersection(doc_tokens))
        if overlap > 0:
            scores[rec.id] = float(overlap) / (len(term_set) + 0.1 * math.log1p(len(doc_tokens)))
    return scores


def _recency_score(record: Record, *, now_dt: datetime, half_life_days: float) -> float:
    ref_time = record.updated_at or record.created_at
    if ref_time is None or half_life_days <= 0.0:
        return 0.5
    ref_utc = normalize_utc(ref_time)
    age_days = max(0.0, (now_dt - ref_utc).total_seconds() / 86400.0)
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def _conflict_key(record: Record) -> tuple[str, ...] | None:
    payload = record.payload
    chunk_suffix = (f"chunk:{payload['chunk_index']}",) if "chunk_index" in payload else ()
    if "fact_key" in payload:
        return ("fact_key", str(payload["fact_key"]), *chunk_suffix)
    if "subject" in payload and "predicate" in payload:
        return ("triple", str(payload["subject"]), str(payload["predicate"]), *chunk_suffix)
    return None


def _conflict_value(record: Record) -> str:
    if "value" in record.payload:
        return str(record.payload["value"]).strip().lower()
    return record.search_text.strip().lower()


def _detect_flags(
    included_records: Sequence[Record],
    *,
    now_dt: datetime,
    policy: InterpretPolicy,
    pre_flags: Sequence[ContextFlag],
) -> tuple[ContextFlag, ...]:
    flags: list[ContextFlag] = list(pre_flags)

    stale_ids: list[str] = []
    for rec in included_records:
        kp = policy.policy_for(rec.kind)
        if kp.stale_after_seconds is None:
            continue
        ref_time = rec.updated_at or rec.created_at
        if ref_time is None:
            continue
        age_seconds = (now_dt - normalize_utc(ref_time)).total_seconds()
        if age_seconds > kp.stale_after_seconds:
            stale_ids.append(rec.id)
    if stale_ids:
        flags.append(
            ContextFlag(
                kind="stale",
                record_ids=tuple(stale_ids),
                detail=f"{len(stale_ids)} included record(s) exceeded stale_after_seconds",
            )
        )

    groups: dict[tuple[str, str, tuple[str, ...]], list[Record]] = defaultdict(list)
    for rec in included_records:
        key = _conflict_key(rec)
        if key is not None:
            groups[(rec.namespace, rec.kind, key)].append(rec)

    for (_, _, key), group_recs in groups.items():
        distinct_values = {_conflict_value(r) for r in group_recs}
        if len(distinct_values) > 1:
            flags.append(
                ContextFlag(
                    kind="conflicting",
                    record_ids=tuple(r.id for r in group_recs),
                    detail=f"Conflicting values for {':'.join(key)}",
                )
            )

    return tuple(flags)


def _resolve_evidence_status(
    included_records: Sequence[Record],
    included_matched: Sequence[MatchedItem],
    flags: Sequence[ContextFlag],
    *,
    policy: InterpretPolicy,
    has_embedder: bool,
) -> EvidenceStatus:
    if not included_records:
        return "none"
    top_rec = included_records[0]
    top_match = included_matched[0]
    top_kp = policy.policy_for(top_rec.kind)
    top_flagged = any(
        top_rec.id in flag.record_ids for flag in flags if flag.kind in ("stale", "conflicting")
    )
    if has_embedder:
        cos = top_match.cosine_score
        meets_high_signal = (cos is not None and cos >= top_kp.high_cosine) or (
            top_match.bm25_score is not None and cos is not None and cos >= top_kp.min_cosine
        )
    else:
        meets_high_signal = top_match.bm25_score is not None
    if meets_high_signal and not top_flagged:
        return "high"
    return "low"


def run_interpret_pipeline(
    *,
    query: str,
    namespace: str,
    now_dt: datetime,
    pinned_records: Sequence[Record],
    dynamic_candidates: Sequence[Record],
    lexical_scores: Mapping[str, float],
    cosine_scores: Mapping[str, float],
    pre_dropped: Sequence[DroppedItem],
    pre_flags: Sequence[ContextFlag],
    buffer_items: Sequence[RawBufferItem],
    system_rules: Sequence[str],
    context_budget: int,
    full_prompt_budget: int | None,
    policy: InterpretPolicy,
    tokenizer: Tokenizer,
    interpreter: Interpreter,
    start_time: float,
    has_embedder: bool = False,
) -> InterpretResult:
    """Shared deterministic ranking, gating, budgeting, and trace assembly pipeline."""
    sorted_pinned = sorted(pinned_records, key=lambda r: (r.kind, r.id))
    static_prefix = interpreter.format_static(
        system_rules=system_rules, pinned_records=sorted_pinned
    )
    static_tokens = tokenizer.count_tokens(static_prefix) if static_prefix else 0
    extra_flags: list[ContextFlag] = list(pre_flags)
    if full_prompt_budget is not None:
        if static_tokens >= full_prompt_budget:
            extra_flags.append(
                ContextFlag(
                    kind="budget_starved",
                    record_ids=(),
                    detail=(
                        f"static_tokens ({static_tokens}) exhausted "
                        f"full_prompt_budget ({full_prompt_budget})"
                    ),
                )
            )
        effective_budget = min(context_budget, max(0, full_prompt_budget - static_tokens))
    else:
        effective_budget = max(0, context_budget)

    dropped: list[DroppedItem] = list(pre_dropped)
    gated: list[Record] = []

    for rec in dynamic_candidates:
        bm25 = lexical_scores.get(rec.id)
        cosine = cosine_scores.get(rec.id)
        kp = policy.policy_for(rec.kind)
        has_lexical = bm25 is not None and bm25 > 0.0
        has_vector = cosine is not None and cosine >= kp.min_cosine
        if has_lexical or has_vector:
            gated.append(rec)
        else:
            dropped.append(
                DroppedItem(
                    record_id=rec.id,
                    kind=rec.kind,
                    reason="below_relevance_floor",
                    final_score=None,
                    cosine_score=cosine,
                    bm25_score=bm25,
                )
            )

    fts_ordered = sorted(
        (r for r in gated if lexical_scores.get(r.id, 0.0) > 0.0),
        key=lambda r: (-lexical_scores[r.id], r.id),
    )
    fts_ranks = {r.id: rank for rank, r in enumerate(fts_ordered, start=1)}

    vec_ordered = sorted(
        (
            r
            for r in gated
            if (cos := cosine_scores.get(r.id)) is not None
            and cos >= policy.policy_for(r.kind).min_cosine
        ),
        key=lambda r: (-cosine_scores[r.id], r.id),
    )
    vec_ranks = {r.id: rank for rank, r in enumerate(vec_ordered, start=1)}

    rrf_scale = 1.0 / (policy.rrf_k + 1)
    scored_candidates: list[tuple[Record, float, float, int | None, int | None]] = []
    for rec in gated:
        f_rank = fts_ranks.get(rec.id)
        v_rank = vec_ranks.get(rec.id)
        rrf = (1.0 / (policy.rrf_k + f_rank) if f_rank is not None else 0.0) + (
            1.0 / (policy.rrf_k + v_rank) if v_rank is not None else 0.0
        )
        recency = _recency_score(
            rec, now_dt=now_dt, half_life_days=policy.recency_half_life_days
        )
        final_score = rrf + rrf_scale * (
            policy.importance_weight * rec.importance + policy.recency_weight * recency
        )
        scored_candidates.append((rec, rrf, final_score, f_rank, v_rank))

    scored_candidates.sort(key=lambda item: (-item[2], -item[0].importance, item[0].id))

    buffer_window: list[RawBufferItem] = []
    formatted_buffer: list[str] = []
    chosen_buffer_indices: set[int] = set()
    if policy.include_raw_buffer and buffer_items and effective_budget > 0:
        buffer_window = list(buffer_items[: policy.max_buffer_items])
        formatted_buffer = [interpreter.format_buffer_item(item) for item in buffer_window]
        clamped_ratio = max(0.0, min(1.0, policy.buffer_budget_ratio))
        buffer_reserve = min(
            effective_budget,
            max(policy.min_buffer_tokens, int(effective_budget * clamped_ratio)),
        )
        for idx in range(len(buffer_window) - 1, -1, -1):
            trial_indices = sorted(chosen_buffer_indices | {idx})
            trial_dynamic = interpreter.join_dynamic(
                record_blocks=[],
                buffer_blocks=[formatted_buffer[i] for i in trial_indices],
            )
            trial_tokens = tokenizer.count_tokens(trial_dynamic) if trial_dynamic else 0
            if trial_tokens <= buffer_reserve:
                chosen_buffer_indices.add(idx)

    reserved_buffer_blocks = [formatted_buffer[i] for i in sorted(chosen_buffer_indices)]

    kind_counts: dict[str, int] = defaultdict(int)
    accepted_blocks: list[tuple[str, str]] = []
    included_records: list[Record] = []
    included_matched: list[MatchedItem] = []
    all_matched: list[MatchedItem] = []

    for rec, rrf, final_score, f_rank, v_rank in scored_candidates:
        bm25 = lexical_scores.get(rec.id)
        cosine = cosine_scores.get(rec.id)
        kp = policy.policy_for(rec.kind)
        if kind_counts[rec.kind] >= kp.max_items:
            dropped.append(
                DroppedItem(
                    record_id=rec.id,
                    kind=rec.kind,
                    reason="kind_cap_exceeded",
                    final_score=final_score,
                    cosine_score=cosine,
                    bm25_score=bm25,
                )
            )
            all_matched.append(
                MatchedItem(
                    record_id=rec.id,
                    kind=rec.kind,
                    rrf_score=rrf,
                    final_score=final_score,
                    cosine_score=cosine,
                    bm25_score=bm25,
                    fts_rank=f_rank,
                    vector_rank=v_rank,
                    token_count=0,
                    included=False,
                )
            )
            continue

        block = interpreter.format_record(rec)
        block_tokens = tokenizer.count_tokens(block)
        candidate_dynamic = interpreter.join_dynamic(
            record_blocks=[*accepted_blocks, (rec.kind, block)],
            buffer_blocks=reserved_buffer_blocks,
        )
        candidate_tokens = tokenizer.count_tokens(candidate_dynamic) if candidate_dynamic else 0
        if candidate_tokens <= effective_budget:
            kind_counts[rec.kind] += 1
            accepted_blocks.append((rec.kind, block))
            included_records.append(rec)
            matched_entry = MatchedItem(
                record_id=rec.id,
                kind=rec.kind,
                rrf_score=rrf,
                final_score=final_score,
                cosine_score=cosine,
                bm25_score=bm25,
                fts_rank=f_rank,
                vector_rank=v_rank,
                token_count=block_tokens,
                included=True,
            )
            included_matched.append(matched_entry)
            all_matched.append(matched_entry)
        else:
            dropped.append(
                DroppedItem(
                    record_id=rec.id,
                    kind=rec.kind,
                    reason="budget_exceeded",
                    final_score=final_score,
                    cosine_score=cosine,
                    bm25_score=bm25,
                )
            )
            all_matched.append(
                MatchedItem(
                    record_id=rec.id,
                    kind=rec.kind,
                    rrf_score=rrf,
                    final_score=final_score,
                    cosine_score=cosine,
                    bm25_score=bm25,
                    fts_rank=f_rank,
                    vector_rank=v_rank,
                    token_count=block_tokens,
                    included=False,
                )
            )

    if buffer_window:
        for idx in range(len(buffer_window) - 1, -1, -1):
            if idx in chosen_buffer_indices:
                continue
            trial_indices = sorted(chosen_buffer_indices | {idx})
            trial_dynamic = interpreter.join_dynamic(
                record_blocks=accepted_blocks,
                buffer_blocks=[formatted_buffer[i] for i in trial_indices],
            )
            trial_tokens = tokenizer.count_tokens(trial_dynamic) if trial_dynamic else 0
            if trial_tokens <= effective_budget:
                chosen_buffer_indices.add(idx)

    sorted_buffer_indices = sorted(chosen_buffer_indices)
    accepted_buffer_ids = [buffer_window[i].id for i in sorted_buffer_indices]
    accepted_buffer_blocks = [formatted_buffer[i] for i in sorted_buffer_indices]

    dynamic_context = interpreter.join_dynamic(
        record_blocks=accepted_blocks,
        buffer_blocks=accepted_buffer_blocks,
    )
    dynamic_tokens = tokenizer.count_tokens(dynamic_context) if dynamic_context else 0
    flags = _detect_flags(
        included_records,
        now_dt=now_dt,
        policy=policy,
        pre_flags=extra_flags,
    )
    evidence_status = _resolve_evidence_status(
        included_records,
        included_matched,
        flags,
        policy=policy,
        has_embedder=has_embedder,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    trace = InterpretTrace(
        query=query,
        namespace=namespace,
        profile=interpreter.profile,
        candidate_count=len(dynamic_candidates),
        matched=tuple(all_matched),
        dropped=tuple(dropped),
        buffer_item_ids=tuple(accepted_buffer_ids),
        flags=flags,
        static_tokens=static_tokens,
        dynamic_tokens=dynamic_tokens,
        total_tokens=static_tokens + dynamic_tokens,
        context_budget=context_budget,
        full_prompt_budget=full_prompt_budget,
        elapsed_ms=elapsed_ms,
    )
    return InterpretResult(
        static_prefix=static_prefix,
        dynamic_context=dynamic_context,
        evidence_status=evidence_status,
        trace=trace,
    )


def interpret_records(
    query: str,
    records: Sequence[Record],
    *,
    namespace: str = "default",
    embeddings: Sequence[Sequence[float] | None] | None = None,
    query_embedding: Sequence[float] | None = None,
    system_rules: Sequence[str] = (),
    buffer_items: Sequence[RawBufferItem] = (),
    context_budget: int = 600,
    full_prompt_budget: int | None = None,
    policy: InterpretPolicy | None = None,
    tokenizer: Tokenizer | None = None,
    interpreter: Interpreter | None = None,
    now: datetime | None = None,
) -> InterpretResult:
    """Stateless deterministic read path over caller-supplied records."""
    start_time = time.perf_counter()
    if embeddings is not None and len(embeddings) != len(records):
        raise ValueError("embeddings length must match records length.")

    now_dt = normalize_utc(now)
    active_policy = policy or InterpretPolicy()
    active_tokenizer = tokenizer or ConservativeTokenizer()
    active_interpreter = interpreter or CompactInterpreter()

    superseded_ids = {r.supersedes_id for r in records if r.supersedes_id is not None}

    pinned_records: list[Record] = []
    dynamic_records: list[Record] = []
    vec_pairs: list[tuple[str, NDArray[np.float32]]] = []
    pre_dropped: list[DroppedItem] = []

    for idx, rec in enumerate(records):
        if rec.namespace != namespace:
            continue
        if rec.id in superseded_ids:
            pre_dropped.append(DroppedItem(record_id=rec.id, kind=rec.kind, reason="superseded"))
            continue
        if (rec.valid_from is not None and normalize_utc(rec.valid_from) > now_dt) or (
            rec.valid_until is not None and normalize_utc(rec.valid_until) <= now_dt
        ):
            pre_dropped.append(DroppedItem(record_id=rec.id, kind=rec.kind, reason="expired"))
            continue
        if rec.pinned:
            pinned_records.append(rec)
            continue

        dynamic_records.append(rec)
        if embeddings is not None and embeddings[idx] is not None:
            vec_pairs.append((rec.id, np.asarray(embeddings[idx], dtype=np.float32)))

    lexical_scores = _stateless_lexical_scores(query, dynamic_records)
    cosine_scores: dict[str, float] = {}
    if query_embedding is not None and vec_pairs:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        cosine_scores = compute_cosine_scores(q_vec, vec_pairs)

    ns_buffer = [b for b in buffer_items if b.namespace == namespace and b.status == "pending"]
    return run_interpret_pipeline(
        query=query,
        namespace=namespace,
        now_dt=now_dt,
        pinned_records=pinned_records,
        dynamic_candidates=dynamic_records,
        lexical_scores=lexical_scores,
        cosine_scores=cosine_scores,
        pre_dropped=pre_dropped,
        pre_flags=(),
        buffer_items=ns_buffer,
        system_rules=system_rules,
        context_budget=context_budget,
        full_prompt_budget=full_prompt_budget,
        policy=active_policy,
        tokenizer=active_tokenizer,
        interpreter=active_interpreter,
        start_time=start_time,
        has_embedder=query_embedding is not None,
    )
