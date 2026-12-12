"""Strict exact-match scoring, abstention detection, and metric aggregation."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from benchmarks.dataset import BenchmarkQuestion, QuestionCategory

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

_ABSTENTION_MARKERS: tuple[str, ...] = (
    "i dont know",
    "dont know",
    "do not know",
    "does not contain",
    "does not state",
    "does not mention",
    "not mentioned",
    "no mention",
    "no information",
    "not enough information",
    "cannot be determined",
    "cant determine",
    "not provided",
    "unknown",
    "unanswerable",
    "not stated",
    "insufficient information",
    "no evidence",
    "none provided",
)


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """Per-question prediction, correctness, token, and latency measurements."""

    question_id: str
    conversation_id: str
    category: QuestionCategory
    sub_category: str
    condition: str
    question: str
    gold_answer: str
    prediction: str
    correct: bool
    abstained: bool
    hallucinated: bool
    prompt_tokens: int
    generation_tokens: int
    interpret_ms: float
    ttft_ms: float
    total_ms: float
    evidence_status: str = "n/a"
    skipped_llm: bool = False


@dataclass(frozen=True, slots=True)
class ConditionSummary:
    """Aggregated benchmark metrics for one experimental condition."""

    condition: str
    total_questions: int
    answerable_count: int
    answer_accuracy: float
    unanswerable_count: int
    abstention_rate: float
    hallucination_rate: float
    updated_fact_count: int
    updated_fact_accuracy: float
    mean_prompt_tokens: float
    p95_prompt_tokens: float
    mean_interpret_ms: float
    p95_interpret_ms: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    mean_llm_ttft_ms: float
    p95_llm_ttft_ms: float
    skipped_llm_count: int
    answer_f1: float = 0.0


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Paired candidate-vs-baseline comparison over shared answerable questions."""

    candidate: str
    baseline: str
    n: int
    em_diff: float
    em_ci_low: float
    em_ci_high: float
    only_candidate: int
    only_baseline: int
    mcnemar_p: float
    f1_diff: float
    f1_ci_low: float
    f1_ci_high: float

    @property
    def em_significant(self) -> bool:
        """True when the paired exact-match CI excludes zero."""
        return self.em_ci_low > 0.0 or self.em_ci_high < 0.0

    @property
    def f1_significant(self) -> bool:
        """True when the paired token-F1 CI excludes zero."""
        return self.f1_ci_low > 0.0 or self.f1_ci_high < 0.0


def strip_thinking(text: str) -> str:
    """Remove Qwen-style <think> blocks if emitted."""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _THINK_OPEN_RE.sub(" ", cleaned)
    return cleaned.strip()


def normalize_answer(text: str) -> str:
    """Normalize prediction or reference text for strict exact-match comparison."""
    cleaned = strip_thinking(text).lower()
    cleaned = cleaned.translate(_PUNCT_TABLE)
    cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def is_abstention(text: str) -> bool:
    """Return True when the model output expresses explicit abstention."""
    norm = normalize_answer(text)
    if not norm:
        return True
    return any(marker in norm for marker in _ABSTENTION_MARKERS)


def score_prediction(question: BenchmarkQuestion, prediction: str) -> tuple[bool, bool, bool]:
    """Return (correct, abstained, hallucinated) for one question prediction."""
    abstained = is_abstention(prediction)
    if question.category == "unanswerable":
        return (abstained, abstained, not abstained)
    exact = (not abstained) and (normalize_answer(prediction) == normalize_answer(question.answer))
    return (exact, abstained, False)


def token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between normalized prediction and gold (0.0 when either is empty)."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def result_f1(result: QuestionResult) -> float:
    """Token-F1 for one result; an abstention scores 0.0, matching exact-match scoring."""
    if result.abstained:
        return 0.0
    return token_f1(result.prediction, result.gold_answer)


def mcnemar_exact(only_candidate: int, only_baseline: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant-pair counts."""
    total = only_candidate + only_baseline
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(only_candidate, only_baseline) + 1))
    return min(1.0, 2.0 * tail / (1 << total))


def paired_bootstrap_ci(
    diffs: Sequence[float], *, n_resamples: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Seeded percentile 95% CI of the mean of paired differences."""
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples))
    lo = means[int(0.025 * (n_resamples - 1))]
    hi = means[int(math.ceil(0.975 * (n_resamples - 1)))]
    return (lo, hi)


def compare_conditions(
    results: Sequence[QuestionResult],
    candidate: str,
    baseline: str,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> PairedComparison | None:
    """Pair answerable questions shared by both conditions; None when no pair exists."""
    cand = {
        (r.conversation_id, r.question_id): r
        for r in results
        if r.condition == candidate and r.category == "answerable"
    }
    base = {
        (r.conversation_id, r.question_id): r
        for r in results
        if r.condition == baseline and r.category == "answerable"
    }
    keys = sorted(cand.keys() & base.keys())
    if not keys:
        return None
    em_diffs = [float(cand[k].correct) - float(base[k].correct) for k in keys]
    f1_diffs = [result_f1(cand[k]) - result_f1(base[k]) for k in keys]
    only_cand = sum(1 for d in em_diffs if d > 0)
    only_base = sum(1 for d in em_diffs if d < 0)
    em_lo, em_hi = paired_bootstrap_ci(em_diffs, n_resamples=n_resamples, seed=seed)
    f1_lo, f1_hi = paired_bootstrap_ci(f1_diffs, n_resamples=n_resamples, seed=seed)
    return PairedComparison(
        candidate=candidate,
        baseline=baseline,
        n=len(keys),
        em_diff=_mean(em_diffs),
        em_ci_low=em_lo,
        em_ci_high=em_hi,
        only_candidate=only_cand,
        only_baseline=only_base,
        mcnemar_p=mcnemar_exact(only_cand, only_base),
        f1_diff=_mean(f1_diffs),
        f1_ci_low=f1_lo,
        f1_ci_high=f1_hi,
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute a linear-interpolated percentile over numeric values (0.0 if empty)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_results(condition: str, results: Sequence[QuestionResult]) -> ConditionSummary:
    """Aggregate per-question results into condition summary metrics."""
    ans_rows = [r for r in results if r.category == "answerable"]
    unans_rows = [r for r in results if r.category == "unanswerable"]
    upd_rows = [r for r in results if r.category == "updated_fact"]

    ans_acc = _mean([1.0 if r.correct else 0.0 for r in ans_rows])
    ans_f1 = _mean([result_f1(r) for r in ans_rows])
    abst_rate = _mean([1.0 if r.abstained else 0.0 for r in unans_rows])
    hall_rate = _mean([1.0 if r.hallucinated else 0.0 for r in unans_rows])
    upd_acc = _mean([1.0 if r.correct else 0.0 for r in upd_rows])

    prompt_tokens = [float(r.prompt_tokens) for r in results]
    interpret_times = [r.interpret_ms for r in results]
    all_ttft = [r.ttft_ms for r in results]
    llm_ttft = [r.ttft_ms for r in results if not r.skipped_llm]
    skipped_count = sum(1 for r in results if r.skipped_llm)

    return ConditionSummary(
        condition=condition,
        total_questions=len(results),
        answerable_count=len(ans_rows),
        answer_accuracy=ans_acc,
        unanswerable_count=len(unans_rows),
        abstention_rate=abst_rate,
        hallucination_rate=hall_rate,
        updated_fact_count=len(upd_rows),
        updated_fact_accuracy=upd_acc,
        mean_prompt_tokens=_mean(prompt_tokens),
        p95_prompt_tokens=percentile(prompt_tokens, 95.0),
        mean_interpret_ms=_mean(interpret_times),
        p95_interpret_ms=percentile(interpret_times, 95.0),
        mean_ttft_ms=_mean(all_ttft),
        p95_ttft_ms=percentile(all_ttft, 95.0),
        mean_llm_ttft_ms=_mean(llm_ttft),
        p95_llm_ttft_ms=percentile(llm_ttft, 95.0),
        skipped_llm_count=skipped_count,
        answer_f1=ans_f1,
    )
