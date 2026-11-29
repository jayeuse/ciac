"""Unit tests for hybrid RRF retrieval, gating, caps, flags, and evidence_status."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from ciac.retrieval import interpret_records
from ciac.types import InterpretPolicy, KindPolicy, Record


def _dt(offset_days: float = 0.0) -> datetime:
    return datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC) - timedelta(days=offset_days)


def test_hybrid_rrf_boosts_dual_signal_and_breaks_ties_deterministically() -> None:
    now = _dt()
    records = [
        Record(
            id="r_vec_only",
            namespace="ns",
            kind="memory",
            search_text="morning caffeine routine",
            importance=0.5,
            created_at=now,
        ),
        Record(
            id="r_both",
            namespace="ns",
            kind="memory",
            search_text="Jay drinks espresso every morning",
            importance=0.5,
            created_at=now,
        ),
        Record(
            id="r_lex_only",
            namespace="ns",
            kind="memory",
            search_text="espresso machine calibration guide",
            importance=0.5,
            created_at=now,
        ),
    ]
    embeddings = [
        [0.95, 0.05],  # highest vector, no lexical hit on "espresso"
        [0.90, 0.10],  # strong vector AND lexical hit on "espresso"
        [0.00, 1.00],  # weak vector, lexical hit on "espresso"
    ]

    result = interpret_records(
        "espresso",
        records,
        namespace="ns",
        embeddings=embeddings,
        query_embedding=[1.0, 0.0],
        now=now,
    )

    included_ids = [m.record_id for m in result.trace.matched if m.included]
    assert included_ids[0] == "r_both"
    assert set(included_ids) == {"r_both", "r_vec_only", "r_lex_only"}


def test_relevance_gate_drops_rank1_weak_vector_candidate() -> None:
    now = _dt()
    records = [
        Record(
            id="weak_rank1",
            namespace="ns",
            kind="memory",
            search_text="unrelated weather report",
            created_at=now,
        )
    ]
    result = interpret_records(
        "espresso",
        records,
        namespace="ns",
        embeddings=[[0.1, 0.995]],  # cosine ~ 0.10 < default min_cosine 0.25
        query_embedding=[1.0, 0.0],
        now=now,
    )

    assert result.dynamic_context == ""
    assert result.evidence_status == "none"
    assert len(result.trace.dropped) == 1
    assert result.trace.dropped[0].record_id == "weak_rank1"
    assert result.trace.dropped[0].reason == "below_relevance_floor"


def test_stateless_interpret_records_filters_expired_and_superseded() -> None:
    now = _dt()
    records = [
        Record(
            id="old_mem",
            namespace="ns",
            kind="memory",
            search_text="Jay likes espresso",
            created_at=now - timedelta(days=5),
        ),
        Record(
            id="new_mem",
            namespace="ns",
            kind="memory",
            search_text="Jay likes matcha",
            supersedes_id="old_mem",
            version=2,
            created_at=now,
        ),
        Record(
            id="exp_mem",
            namespace="ns",
            kind="memory",
            search_text="Jay likes temporary promo",
            valid_until=now - timedelta(seconds=1),
            created_at=now - timedelta(days=2),
        ),
    ]

    result = interpret_records("Jay likes", records, namespace="ns", now=now)

    included_ids = [m.record_id for m in result.trace.matched if m.included]
    assert included_ids == ["new_mem"]
    dropped_map = {d.record_id: d.reason for d in result.trace.dropped}
    assert dropped_map["old_mem"] == "superseded"
    assert dropped_map["exp_mem"] == "expired"


def test_per_kind_slot_cap_drops_excess_while_admitting_other_kinds() -> None:
    now = _dt()
    records = [
        Record(
            id="k1",
            namespace="ns",
            kind="knowledge",
            search_text="alpha doc one",
            importance=0.9,
            created_at=now,
        ),
        Record(
            id="k2",
            namespace="ns",
            kind="knowledge",
            search_text="alpha doc two",
            importance=0.8,
            created_at=now,
        ),
        Record(
            id="m1",
            namespace="ns",
            kind="memory",
            search_text="alpha user state",
            importance=0.2,
            created_at=now,
        ),
    ]
    policy = InterpretPolicy(
        kind_policies={
            "knowledge": KindPolicy(max_items=1),
            "memory": KindPolicy(max_items=2),
        }
    )

    result = interpret_records("alpha", records, namespace="ns", policy=policy, now=now)

    included_ids = [m.record_id for m in result.trace.matched if m.included]
    assert "k1" in included_ids
    assert "m1" in included_ids
    assert "k2" not in included_ids
    assert any(
        d.record_id == "k2" and d.reason == "kind_cap_exceeded" for d in result.trace.dropped
    )


def test_stale_detection_emits_flag_and_downgrades_evidence_to_low() -> None:
    now = _dt()
    records = [
        Record(
            id="stale_mem",
            namespace="ns",
            kind="memory",
            search_text="sensor reading warm",
            created_at=now - timedelta(hours=3),
            updated_at=now - timedelta(hours=3),
        )
    ]
    policy = InterpretPolicy(
        kind_policies={"memory": KindPolicy(stale_after_seconds=3600.0)}
    )

    result = interpret_records(
        "sensor",
        records,
        namespace="ns",
        embeddings=[[1.0, 0.0]],
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )

    assert result.evidence_status == "low"
    assert any(f.kind == "stale" and "stale_mem" in f.record_ids for f in result.trace.flags)


def test_conflict_detection_emits_flag_and_downgrades_evidence_to_low() -> None:
    now = _dt()
    records = [
        Record(
            id="c1",
            namespace="ns",
            kind="memory",
            search_text="Jay favorite drink espresso",
            payload={"fact_key": "favorite_drink", "value": "espresso"},
            importance=0.8,
            created_at=now,
        ),
        Record(
            id="c2",
            namespace="ns",
            kind="memory",
            search_text="Jay favorite drink matcha",
            payload={"fact_key": "favorite_drink", "value": "matcha"},
            importance=0.6,
            created_at=now,
        ),
    ]

    result = interpret_records(
        "favorite drink",
        records,
        namespace="ns",
        embeddings=[[1.0, 0.0], [0.9, 0.1]],
        query_embedding=[1.0, 0.0],
        now=now,
    )

    assert result.evidence_status == "low"
    conflict_flags = [f for f in result.trace.flags if f.kind == "conflicting"]
    assert len(conflict_flags) == 1
    assert set(conflict_flags[0].record_ids) == {"c1", "c2"}


def test_evidence_status_levels_high_low_none() -> None:
    now = _dt()
    rec = Record(
        id="r1",
        namespace="ns",
        kind="memory",
        search_text="unrelated lexical label",
        created_at=now,
    )
    policy = InterpretPolicy(
        kind_policies={"memory": KindPolicy(min_cosine=0.25, high_cosine=0.70)}
    )

    high_res = interpret_records(
        "vector query",
        [rec],
        namespace="ns",
        embeddings=[[0.9, 0.1]],  # cosine > 0.70
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )
    assert high_res.evidence_status == "high"

    low_res = interpret_records(
        "vector query",
        [rec],
        namespace="ns",
        embeddings=[[0.4, 0.9165]],  # cosine ~ 0.40 >= 0.25 and < 0.70
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )
    assert low_res.evidence_status == "low"

    none_res = interpret_records(
        "vector query",
        [rec],
        namespace="ns",
        embeddings=[[0.05, 0.9987]],  # cosine < 0.25
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )
    assert none_res.evidence_status == "none"


def test_fts5_only_hit_with_weak_vector_is_low_evidence_when_embedder_active() -> None:
    now = _dt()
    rec = Record(
        id="r_lex",
        namespace="ns",
        kind="memory",
        search_text="Jay drinks espresso every morning",
        created_at=now,
    )
    policy = InterpretPolicy(
        kind_policies={"memory": KindPolicy(min_cosine=0.25, high_cosine=0.70)}
    )

    weak_vec_res = interpret_records(
        "espresso",
        [rec],
        namespace="ns",
        embeddings=[[0.0, 1.0]],  # cosine = 0.0 < min_cosine
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )
    assert weak_vec_res.evidence_status == "low"

    cleared_min_res = interpret_records(
        "espresso",
        [rec],
        namespace="ns",
        embeddings=[[0.35, 0.9367]],  # cosine ~ 0.35 >= min_cosine (0.25)
        query_embedding=[1.0, 0.0],
        policy=policy,
        now=now,
    )
    assert cleared_min_res.evidence_status == "high"

    no_embedder_res = interpret_records(
        "espresso",
        [rec],
        namespace="ns",
        policy=policy,
        now=now,
    )
    assert no_embedder_res.evidence_status == "high"


def test_budget_starved_flag_emitted_when_static_exhausts_full_prompt_budget() -> None:
    now = _dt()
    rec = Record(
        id="r1",
        namespace="ns",
        kind="memory",
        search_text="espresso habit",
        created_at=now,
    )
    result = interpret_records(
        "espresso",
        [rec],
        namespace="ns",
        system_rules=("Always follow every single rule strictly without exception.",),
        context_budget=400,
        full_prompt_budget=5,
        now=now,
    )

    assert result.dynamic_context == ""
    assert result.evidence_status == "none"
    assert any(f.kind == "budget_starved" for f in result.trace.flags)
