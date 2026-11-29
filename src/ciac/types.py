"""Core data types and policy definitions for ciac."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

EvidenceStatus = Literal["high", "low", "none"]
DropReason = Literal[
    "below_relevance_floor",
    "kind_cap_exceeded",
    "budget_exceeded",
    "expired",
    "superseded",
    "embedding_model_mismatch",
]
BufferStatus = Literal["pending", "compacted", "failed"]
FlagKind = Literal["stale", "conflicting", "embedding_mismatch", "budget_starved"]
CompileStatus = Literal["compacted", "fallback", "failed", "empty"]


@dataclass(frozen=True, slots=True)
class Record:
    """Typed memory or knowledge record stored with a fixed envelope and JSON payload."""

    id: str
    namespace: str
    kind: str
    search_text: str
    payload: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    pinned: bool = False
    version: int = 1
    supersedes_id: str | None = None
    source_type: str = ""
    source_id: str = ""
    embedding_model: str = ""
    schema_version: int = 1
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class RawBufferItem:
    """Short-term uncompacted input item readable prior to async compaction."""

    id: str
    namespace: str
    kind: str
    content: str
    metadata: dict[str, Any]
    source_type: str
    source_id: str
    status: BufferStatus
    created_at: datetime
    compacted_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class KindPolicy:
    """Per-kind retrieval gating, slot cap, and staleness configuration."""

    min_cosine: float = 0.25
    high_cosine: float = 0.55
    max_items: int = 5
    stale_after_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class InterpretPolicy:
    """Deterministic ranking, gating, and rendering policy for interpret()."""

    rrf_k: int = 60
    importance_weight: float = 0.15
    recency_weight: float = 0.10
    recency_half_life_days: float = 30.0
    default_kind_policy: KindPolicy = field(default_factory=KindPolicy)
    kind_policies: Mapping[str, KindPolicy] = field(default_factory=dict)
    include_raw_buffer: bool = True
    max_buffer_items: int = 5
    buffer_budget_ratio: float = 0.25
    min_buffer_tokens: int = 0

    def policy_for(self, kind: str) -> KindPolicy:
        """Return the configured KindPolicy for `kind`, or the default policy."""
        return self.kind_policies.get(kind, self.default_kind_policy)


@dataclass(frozen=True, slots=True)
class MatchedItem:
    """Trace entry for a candidate record evaluated for context inclusion."""

    record_id: str
    kind: str
    rrf_score: float
    final_score: float
    cosine_score: float | None
    bm25_score: float | None
    fts_rank: int | None
    vector_rank: int | None
    token_count: int
    included: bool


@dataclass(frozen=True, slots=True)
class DroppedItem:
    """Trace entry for a candidate record excluded from rendered dynamic context."""

    record_id: str
    kind: str
    reason: DropReason
    final_score: float | None = None
    cosine_score: float | None = None
    bm25_score: float | None = None


@dataclass(frozen=True, slots=True)
class ContextFlag:
    """Diagnostic warning emitted on stale, conflicting, or mismatched records."""

    kind: FlagKind
    record_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class InterpretTrace:
    """Full deterministic audit trace produced by interpret()."""

    query: str
    namespace: str
    profile: str
    candidate_count: int
    matched: tuple[MatchedItem, ...]
    dropped: tuple[DroppedItem, ...]
    buffer_item_ids: tuple[str, ...]
    flags: tuple[ContextFlag, ...]
    static_tokens: int
    dynamic_tokens: int
    total_tokens: int
    context_budget: int
    full_prompt_budget: int | None
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class InterpretResult:
    """KV-cache-split context output with explicit retrieval evidence status and trace."""

    static_prefix: str
    dynamic_context: str
    evidence_status: EvidenceStatus
    trace: InterpretTrace


@dataclass(frozen=True, slots=True)
class IngestItem:
    """Input item accepted by RuleCompiler and Ciac.ingest()."""

    search_text: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    id: str | None = None
    kind: str | None = None
    importance: float = 0.5
    pinned: bool = False
    source_type: str = ""
    source_id: str = ""
    valid_from: datetime | None = None
    valid_until: datetime | None = None


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Summary of a deterministic Ciac.ingest() write operation."""

    inserted_ids: tuple[str, ...]
    superseded_ids: tuple[str, ...]
    unchanged_ids: tuple[str, ...]
    chunk_count: int


@dataclass(frozen=True, slots=True)
class CompileResult:
    """Summary of an async Ciac.compile() compaction operation."""

    buffer_item_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    updated_ids: tuple[str, ...]
    superseded_ids: tuple[str, ...]
    ignored_count: int
    fallback_record_ids: tuple[str, ...]
    status: CompileStatus
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RebuildResult:
    """Summary of a Ciac.rebuild_embeddings() re-indexing pass."""

    namespace: str
    embedding_model: str
    updated_count: int
    skipped_count: int
