"""Unit tests for the Stage 3 benchmark dataset, scoring, conditions, and reports."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from benchmarks.adapters import GenerationMetrics
from benchmarks.conditions import run_ciac, run_plain_rag, run_raw_truncation
from benchmarks.dataset import (
    BenchmarkConversation,
    BenchmarkQuestion,
    BenchmarkTurn,
    load_benchmark_suite,
    parse_locomo_timestamp,
)
from benchmarks.run_benchmark import build_json_report, render_markdown_report, rescore_report
from benchmarks.scoring import (
    QuestionResult,
    compare_conditions,
    is_abstention,
    mcnemar_exact,
    normalize_answer,
    paired_bootstrap_ci,
    percentile,
    score_prediction,
    summarize_results,
    token_f1,
)
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import InterpretPolicy, KindPolicy


def _dt(hours: int = 0) -> datetime:
    return datetime(2026, 5, 1, 12, 0, tzinfo=UTC) + timedelta(hours=hours)


class _FakeEmbedder:
    @property
    def model_id(self) -> str:
        return "fake-embed-v1"

    def embed_query(self, text: str) -> Sequence[float]:
        lowered = text.lower()
        if "coffee" in lowered or "espresso" in lowered or "matcha" in lowered:
            return [1.0, 0.0, 0.0]
        if "city" in lowered or "seattle" in lowered or "austin" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [self.embed_query(t) for t in texts]


class _FakeLLM:
    def __init__(self, responder: dict[str, str] | None = None) -> None:
        self.calls: list[dict[str, str]] = []
        self._responder = responder or {}

    @property
    def model_id(self) -> str:
        return "fake-3b-model"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        static_prefix: str = "",
        max_tokens: int = 48,
    ) -> GenerationMetrics:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "static_prefix": static_prefix,
            }
        )
        answer = "I don't know"
        for needle, reply in self._responder.items():
            if needle in user_prompt:
                answer = reply
                break
        prompt_tokens = max(1, len(user_prompt.split()) + len(static_prefix.split()))
        return GenerationMetrics(
            text=answer,
            prompt_tokens=prompt_tokens,
            generation_tokens=max(1, len(answer.split())),
            ttft_ms=12.5,
            total_ms=25.0,
            cached_prefix_tokens=len(static_prefix.split()) if static_prefix else 0,
        )


def test_parse_locomo_timestamp_returns_utc_datetime() -> None:
    parsed = parse_locomo_timestamp("1:56 pm on 8 May, 2023")
    assert parsed == datetime(2023, 5, 8, 13, 56, tzinfo=UTC)


def test_load_benchmark_suite_uses_pinned_manifest_and_limit(tmp_path: Path) -> None:
    locomo_payload = [
        {
            "sample_id": "conv-30",
            "conversation": {
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Jon", "dia_id": "D1:1", "text": "Jon opened a dance studio."}
                ],
            },
            "qa": [
                {"question": "What did Jon open?", "answer": "a dance studio", "category": 1},
                {
                    "question": "Where did Jon buy a boat?",
                    "adversarial_answer": "Miami",
                    "category": 5,
                },
            ],
        },
        {
            "sample_id": "conv-26",
            "conversation": {
                "session_1_date_time": "2:00 pm on 9 May, 2023",
                "session_1": [
                    {"speaker": "Caroline", "dia_id": "D1:1", "text": "Caroline went to a group."}
                ],
            },
            "qa": [
                {"question": "Who went to a group?", "answer": "Caroline", "category": 1},
                {
                    "question": "What car does Caroline drive?",
                    "adversarial_answer": "Civic",
                    "category": 5,
                },
            ],
        },
        {
            "sample_id": "conv-41",
            "conversation": {
                "session_1_date_time": "3:00 pm on 10 May, 2023",
                "session_1": [
                    {"speaker": "Maria", "dia_id": "D1:1", "text": "Maria visited Paris."}
                ],
            },
            "qa": [
                {"question": "Where did Maria visit?", "answer": "Paris", "category": 1},
            ],
        },
    ]
    updated_payload = [
        {
            "conversation_id": "upd-conv-1",
            "split": "test",
            "turns": [
                {
                    "turn_id": "u1",
                    "session_id": "session_1",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "speaker": "Mia",
                    "text": "Mia lives in Austin.",
                    "fact_key": "city",
                    "fact_value": "Austin",
                },
                {
                    "turn_id": "u2",
                    "session_id": "session_2",
                    "timestamp": "2026-02-01T00:00:00Z",
                    "speaker": "Mia",
                    "text": "Update: Mia now lives in Seattle.",
                    "fact_key": "city",
                    "fact_value": "Seattle",
                },
            ],
            "questions": [
                {
                    "question_id": "upd-q1",
                    "question": "Where does Mia currently live?",
                    "answer": "Seattle",
                }
            ],
        }
    ]
    manifest = {
        "seed": 42,
        "locomo": {
            "url": "https://example.invalid/locomo10.json",
            "filename": "locomo10.json",
            "sha256": "",
            "dev_conversations": ["conv-30"],
            "test_conversations": ["conv-26", "conv-41"],
            "dev_per_conv": {"answerable": 1, "unanswerable": 1},
            "test_per_conv": {"answerable": 1, "unanswerable": 1},
        },
        "updated_facts_file": "updated_facts.json",
    }
    (tmp_path / "locomo10.json").write_text(json.dumps(locomo_payload), encoding="utf-8")
    (tmp_path / "updated_facts.json").write_text(json.dumps(updated_payload), encoding="utf-8")
    (tmp_path / "slice_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    test_convs = load_benchmark_suite(split="test", limit=2, data_dir=tmp_path)
    total_questions = sum(len(c.questions) for c in test_convs)
    assert total_questions == 2
    assert all(q.split == "test" for c in test_convs for q in c.questions)

    dev_convs = load_benchmark_suite(split="dev", data_dir=tmp_path)
    assert [c.conversation_id for c in dev_convs] == ["conv-30"]
    assert {q.category for q in dev_convs[0].questions} == {"answerable", "unanswerable"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  The Adoption Agencies! ", "adoption agencies"),
        ("<think>reasoning</think> 7 May, 2023.", "7 may 2023"),
        ("A black espresso", "black espresso"),
    ],
)
def test_normalize_answer_strips_think_articles_and_punctuation(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I don't know.", True),
        ("Insufficient information in the provided context.", True),
        ("The provided context does not contain the answer.", True),
        ("The provided context does not state Caroline's reason.", True),
        ("Seattle", False),
    ],
)
def test_is_abstention_detects_explicit_refusals(text: str, expected: bool) -> None:
    assert is_abstention(text) is expected


def test_score_prediction_strict_exact_match_and_abstention() -> None:
    ans_q = BenchmarkQuestion(
        question_id="q1",
        conversation_id="c1",
        split="test",
        category="answerable",
        sub_category="locomo_cat_1",
        question="When did Caroline go?",
        answer="7 May 2023",
    )
    assert score_prediction(ans_q, "7 May, 2023") == (True, False, False)
    assert score_prediction(ans_q, "Caroline went on 7 May 2023") == (False, False, False)

    unans_q = BenchmarkQuestion(
        question_id="q2",
        conversation_id="c1",
        split="test",
        category="unanswerable",
        sub_category="locomo_cat_5_adversarial",
        question="What car does Caroline drive?",
        answer="",
    )
    assert score_prediction(unans_q, "I don't know.") == (True, True, False)
    assert score_prediction(unans_q, "Honda Civic") == (False, False, True)


def test_percentile_and_summarize_results() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    rows = [
        QuestionResult(
            question_id="q1",
            conversation_id="c1",
            category="answerable",
            sub_category="locomo_cat_1",
            condition="ciac",
            question="Q1",
            gold_answer="A1",
            prediction="A1",
            correct=True,
            abstained=False,
            hallucinated=False,
            prompt_tokens=100,
            generation_tokens=3,
            interpret_ms=2.0,
            ttft_ms=10.0,
            total_ms=20.0,
            evidence_status="high",
        ),
        QuestionResult(
            question_id="q2",
            conversation_id="c1",
            category="unanswerable",
            sub_category="locomo_cat_5_adversarial",
            condition="ciac",
            question="Q2",
            gold_answer="",
            prediction="I don't know",
            correct=True,
            abstained=True,
            hallucinated=False,
            prompt_tokens=0,
            generation_tokens=0,
            interpret_ms=1.5,
            ttft_ms=0.0,
            total_ms=1.5,
            evidence_status="none",
            skipped_llm=True,
        ),
        QuestionResult(
            question_id="q3",
            conversation_id="c1",
            category="updated_fact",
            sub_category="updated_fact",
            condition="ciac",
            question="Q3",
            gold_answer="Matcha",
            prediction="Espresso",
            correct=False,
            abstained=False,
            hallucinated=False,
            prompt_tokens=120,
            generation_tokens=2,
            interpret_ms=3.0,
            ttft_ms=14.0,
            total_ms=24.0,
            evidence_status="high",
        ),
    ]
    summary = summarize_results("ciac", rows)
    assert summary.answer_accuracy == pytest.approx(1.0)
    assert summary.abstention_rate == pytest.approx(1.0)
    assert summary.hallucination_rate == pytest.approx(0.0)
    assert summary.updated_fact_accuracy == pytest.approx(0.0)
    assert summary.skipped_llm_count == 1
    assert summary.mean_llm_ttft_ms == pytest.approx(12.0)


def test_raw_truncation_clips_oldest_turns_to_fit_budget() -> None:
    conv = BenchmarkConversation(
        conversation_id="c-trunc",
        split="test",
        turns=(
            BenchmarkTurn("t1", "s1", _dt(0), "Mia", "OLD_SECRET_FACT about alpine skiing."),
            BenchmarkTurn("t2", "s1", _dt(1), "Noah", "Recent lunch chat about sandwiches."),
        ),
        questions=(
            BenchmarkQuestion(
                question_id="q1",
                conversation_id="c-trunc",
                split="test",
                category="answerable",
                sub_category="locomo_cat_1",
                question="What did Mia talk about?",
                answer="alpine skiing",
            ),
        ),
    )
    llm = _FakeLLM({"OLD_SECRET_FACT": "alpine skiing"})
    results = run_raw_truncation(conv, llm=llm, tokenizer=ConservativeTokenizer(), raw_budget=10)
    assert len(results) == 1
    assert "OLD_SECRET_FACT" not in llm.calls[0]["user_prompt"]
    assert "Recent lunch chat" in llm.calls[0]["user_prompt"]


def test_plain_rag_returns_top_k_without_relevance_floor() -> None:
    conv = BenchmarkConversation(
        conversation_id="c-rag",
        split="test",
        turns=(
            BenchmarkTurn("t1", "s1", _dt(0), "Mia", "Mia lives in Seattle."),
        ),
        questions=(
            BenchmarkQuestion(
                question_id="q-unans",
                conversation_id="c-rag",
                split="test",
                category="unanswerable",
                sub_category="locomo_cat_5_adversarial",
                question="What coffee does Mia drink?",
                answer="",
            ),
        ),
    )
    llm = _FakeLLM({"Mia lives in Seattle": "Seattle"})
    results = run_plain_rag(
        conv,
        llm=llm,
        embedder=_FakeEmbedder(),
        tokenizer=ConservativeTokenizer(),
        context_budget=500,
        top_k=3,
    )
    assert len(llm.calls) == 1
    assert "Mia lives in Seattle" in llm.calls[0]["user_prompt"]
    assert results[0].hallucinated is True


def test_ciac_supersedes_updated_facts_and_abstains_on_none_evidence() -> None:
    conv = BenchmarkConversation(
        conversation_id="c-ciac",
        split="test",
        turns=(
            BenchmarkTurn(
                "t1",
                "s1",
                _dt(0),
                "Mia",
                "Mia drinks black espresso.",
                fact_key="mia_coffee",
                fact_value="black espresso",
            ),
            BenchmarkTurn(
                "t2",
                "s2",
                _dt(1),
                "Mia",
                "Update: Mia now drinks iced matcha.",
                fact_key="mia_coffee",
                fact_value="iced matcha",
            ),
        ),
        questions=(
            BenchmarkQuestion(
                question_id="q-upd",
                conversation_id="c-ciac",
                split="test",
                category="updated_fact",
                sub_category="updated_fact",
                question="What coffee does Mia drink?",
                answer="iced matcha",
            ),
            BenchmarkQuestion(
                question_id="q-miss",
                conversation_id="c-ciac",
                split="test",
                category="unanswerable",
                sub_category="locomo_cat_5_adversarial",
                question="What telescope did Galileo invent?",
                answer="",
            ),
        ),
    )
    llm = _FakeLLM({"iced matcha": "iced matcha", "black espresso": "black espresso"})
    policy = InterpretPolicy(
        default_kind_policy=KindPolicy(min_cosine=0.5, high_cosine=0.8, max_items=5)
    )
    results = run_ciac(
        conv,
        llm=llm,
        embedder=_FakeEmbedder(),
        tokenizer=ConservativeTokenizer(),
        context_budget=500,
        policy=policy,
    )

    assert results[0].correct is True
    assert results[0].prediction == "iced matcha"
    assert "black espresso" not in llm.calls[0]["user_prompt"]
    assert results[1].evidence_status == "none"
    assert results[1].skipped_llm is True
    assert results[1].abstained is True
    assert len(llm.calls) == 1


def test_report_generation_includes_required_metrics_and_json_shape() -> None:
    sample = QuestionResult(
        question_id="q1",
        conversation_id="c1",
        category="answerable",
        sub_category="locomo_cat_1",
        condition="ciac",
        question="Q?",
        gold_answer="A",
        prediction="A",
        correct=True,
        abstained=False,
        hallucinated=False,
        prompt_tokens=150,
        generation_tokens=2,
        interpret_ms=1.8,
        ttft_ms=15.0,
        total_ms=25.0,
        evidence_status="high",
    )
    summary = summarize_results("ciac", [sample])
    md = render_markdown_report(
        [summary],
        config={"model": "test-model", "embedder": "test-emb", "split": "test"},
        results=[sample],
    )
    payload = build_json_report(
        [summary],
        config={"model": "test-model", "embedder": "test-emb", "split": "test"},
        results=[sample],
    )
    assert "Answer Accuracy" in md
    assert "Hallucination Rate" in md
    assert "Updated-Fact Accuracy" in md
    assert "Mean / p95 Prompt Tokens" in md
    assert payload["config"]["model"] == "test-model"
    assert payload["summaries"][0]["condition"] == "ciac"


def _qr(
    condition: str,
    qid: str,
    *,
    correct: bool,
    prediction: str,
    gold: str = "dance studio",
    category: str = "answerable",
) -> QuestionResult:
    return QuestionResult(
        question_id=qid,
        conversation_id="c1",
        category=category,  # type: ignore[arg-type]
        sub_category="locomo_cat_1",
        condition=condition,
        question="Q?",
        gold_answer=gold,
        prediction=prediction,
        correct=correct,
        abstained=prediction == "I don't know",
        hallucinated=False,
        prompt_tokens=100,
        generation_tokens=3,
        interpret_ms=1.0,
        ttft_ms=10.0,
        total_ms=20.0,
    )


@pytest.mark.parametrize(
    ("prediction", "gold", "expected"),
    [
        ("7 May, 2023", "7 May 2023", 1.0),
        ("Caroline went on 7 May 2023", "7 May 2023", pytest.approx(2 / 3)),
        ("<think>hmm</think> The dance studio", "a dance studio", 1.0),
        ("Honda Civic", "7 May 2023", 0.0),
        ("", "7 May 2023", 0.0),
        ("7 May 2023", "", 0.0),
    ],
)
def test_token_f1_gives_partial_credit_after_normalization(
    prediction: str, gold: str, expected: float
) -> None:
    assert token_f1(prediction, gold) == expected


@pytest.mark.parametrize(
    ("only_candidate", "only_baseline", "expected"),
    [
        (1, 3, pytest.approx(0.625)),
        (6, 2, pytest.approx(0.2890625)),
        (5, 0, pytest.approx(0.0625)),
        (0, 0, 1.0),
        (2, 2, 1.0),
    ],
)
def test_mcnemar_exact_two_sided(only_candidate: int, only_baseline: int, expected: float) -> None:
    assert mcnemar_exact(only_candidate, only_baseline) == expected


def test_paired_bootstrap_ci_is_seeded_and_handles_degenerate_inputs() -> None:
    mixed = [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0]
    first = paired_bootstrap_ci(mixed, n_resamples=2000, seed=7)
    assert first == paired_bootstrap_ci(mixed, n_resamples=2000, seed=7)
    assert first[0] < sum(mixed) / len(mixed) < first[1]
    assert paired_bootstrap_ci([], n_resamples=100) == (0.0, 0.0)
    assert paired_bootstrap_ci([0.0] * 10, n_resamples=100) == (0.0, 0.0)
    assert paired_bootstrap_ci([1.0] * 10, n_resamples=100) == (1.0, 1.0)


def test_compare_conditions_pairs_only_shared_answerable_questions() -> None:
    rows = [
        _qr("cand", "q1", correct=True, prediction="dance studio"),
        _qr("base", "q1", correct=False, prediction="I don't know"),
        _qr("cand", "q2", correct=False, prediction="I don't know"),
        _qr("base", "q2", correct=True, prediction="dance studio"),
        _qr("cand", "q3", correct=True, prediction="dance studio"),
        _qr("base", "q3", correct=True, prediction="dance studio"),
        _qr("cand", "q4", correct=True, prediction="dance studio", category="unanswerable"),
        _qr("base", "q4", correct=False, prediction="Honda", category="unanswerable"),
        _qr("cand", "q5", correct=True, prediction="dance studio"),
    ]
    cmp = compare_conditions(rows, "cand", "base")
    assert cmp is not None
    assert (cmp.n, cmp.only_candidate, cmp.only_baseline) == (3, 1, 1)
    assert cmp.em_diff == pytest.approx(0.0)
    assert cmp.mcnemar_p == pytest.approx(1.0)
    assert compare_conditions(rows, "cand", "missing") is None


def test_summarize_results_reports_answer_f1_with_abstention_as_zero() -> None:
    rows = [
        _qr("c", "q1", correct=False, prediction="Caroline went on 7 May 2023", gold="7 May 2023"),
        _qr("c", "q2", correct=False, prediction="I don't know", gold="7 May 2023"),
    ]
    assert summarize_results("c", rows).answer_f1 == pytest.approx((2 / 3 + 0.0) / 2)


def _paired_rows(*, cand_only: int, base_only: int, both: int) -> list[QuestionResult]:
    rows: list[QuestionResult] = []
    for i in range(cand_only):
        rows.append(_qr("candidate_ciac", f"a{i}", correct=True, prediction="dance studio"))
        rows.append(_qr("baseline_b_plain_rag", f"a{i}", correct=False, prediction="I don't know"))
    for i in range(base_only):
        rows.append(_qr("candidate_ciac", f"b{i}", correct=False, prediction="I don't know"))
        rows.append(_qr("baseline_b_plain_rag", f"b{i}", correct=True, prediction="dance studio"))
    for i in range(both):
        rows.append(_qr("candidate_ciac", f"c{i}", correct=True, prediction="dance studio"))
        rows.append(_qr("baseline_b_plain_rag", f"c{i}", correct=True, prediction="dance studio"))
    return rows


def _report(rows: list[QuestionResult]) -> tuple[str, dict[str, object]]:
    names = ["baseline_b_plain_rag", "candidate_ciac"]
    summaries = [summarize_results(n, [r for r in rows if r.condition == n]) for n in names]
    config = {"model": "m", "embedder": "e", "split": "test"}
    return (
        render_markdown_report(summaries, config=config, results=rows),
        build_json_report(summaries, config=config, results=rows),
    )


def test_report_calls_noise_no_detectable_difference_not_regression() -> None:
    md, payload = _report(_paired_rows(cand_only=1, base_only=3, both=16))
    obs = " ".join(payload["observations"])  # type: ignore[arg-type]
    assert "No detectable difference vs Baseline B (Plain RAG): answer accuracy" in obs
    assert "Regression vs Baseline B (Plain RAG): answer accuracy" not in obs
    assert "Win vs Baseline B (Plain RAG): answer accuracy" not in obs
    assert "Paired Comparisons" in md
    assert "Answer F1" in md
    assert payload["paired_comparisons"][0]["only_baseline"] == 3  # type: ignore[index]


def test_report_calls_win_only_when_paired_ci_excludes_zero() -> None:
    _, payload = _report(_paired_rows(cand_only=30, base_only=0, both=0))
    obs = " ".join(payload["observations"])  # type: ignore[arg-type]
    assert "Win vs Baseline B (Plain RAG): answer accuracy" in obs


def test_rescore_report_rebuilds_summaries_and_paired_stats_from_stored_json(
    tmp_path: Path,
) -> None:
    rows = _paired_rows(cand_only=1, base_only=3, both=16)
    _, payload = _report(rows)
    source = tmp_path / "latest.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out"
    rescore_report(source, out)
    rescored = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert rescored["config"]["rescored_from"] == "latest.json"
    assert rescored["paired_comparisons"][0]["only_candidate"] == 1
    assert [s["condition"] for s in rescored["summaries"]] == [
        "baseline_b_plain_rag",
        "candidate_ciac",
    ]
    assert len(rescored["results"]) == len(rows)
    assert "Paired Comparisons" in (out / "latest.md").read_text(encoding="utf-8")
