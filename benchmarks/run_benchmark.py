"""CLI entry point and Markdown/JSON report generator for Stage 3 benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.adapters import FastEmbedder, LLMBackend, MLXBackend, OpenAICompatibleBackend
from benchmarks.conditions import run_ciac, run_plain_rag, run_raw_truncation
from benchmarks.dataset import SplitName, load_benchmark_suite
from benchmarks.scoring import (
    ConditionSummary,
    PairedComparison,
    QuestionResult,
    compare_conditions,
    summarize_results,
)
from ciac.tokenizer import ConservativeTokenizer


def _fmt_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


_CANDIDATE = "candidate_ciac"
_BASELINES = ("baseline_a_raw_truncation", "baseline_b_plain_rag")


def _paired_comparisons(results: Sequence[QuestionResult]) -> list[PairedComparison]:
    comparisons: list[PairedComparison] = []
    for baseline in _BASELINES:
        cmp = compare_conditions(results, _CANDIDATE, baseline)
        if cmp is not None:
            comparisons.append(cmp)
    return comparisons


def _paired_note(
    label: str,
    metric: str,
    cand_text: str,
    base_text: str,
    *,
    diff: float,
    low: float,
    high: float,
    significant: bool,
    n: int,
    fmt: str,
    unit: str = "",
) -> str:
    detail = f"paired {diff:{fmt}}{unit}, 95% CI [{low:{fmt}}, {high:{fmt}}]{unit}, n={n}"
    if not significant:
        return (
            f"No detectable difference vs {label}: {metric} {cand_text} vs {base_text} ({detail})."
        )
    verdict = "Win" if diff > 0 else "Regression"
    return f"{verdict} vs {label}: {metric} {cand_text} vs {base_text} ({detail})."


def _build_honest_observations(
    summaries: Sequence[ConditionSummary],
    comparisons: Sequence[PairedComparison] = (),
) -> list[str]:
    by_name = {s.condition: s for s in summaries}
    ciac_s = by_name.get("candidate_ciac")
    raw_s = by_name.get("baseline_a_raw_truncation")
    rag_s = by_name.get("baseline_b_plain_rag")
    if ciac_s is None:
        return ["Only partial condition summaries were supplied."]

    cmp_by_baseline = {c.baseline: c for c in comparisons}
    notes: list[str] = []
    pairs = (
        ("Baseline A (Raw Truncation)", raw_s),
        ("Baseline B (Plain RAG)", rag_s),
    )
    for label, baseline in pairs:
        if baseline is None:
            continue
        cmp = cmp_by_baseline.get(baseline.condition)
        if cmp is None:
            notes.append(
                f"Untested vs {label}: answer accuracy {_fmt_pct(ciac_s.answer_accuracy)} "
                f"vs {_fmt_pct(baseline.answer_accuracy)} (no paired data)."
            )
        else:
            notes.append(
                _paired_note(
                    label,
                    "answer accuracy",
                    _fmt_pct(ciac_s.answer_accuracy),
                    _fmt_pct(baseline.answer_accuracy),
                    diff=cmp.em_diff * 100.0,
                    low=cmp.em_ci_low * 100.0,
                    high=cmp.em_ci_high * 100.0,
                    significant=cmp.em_significant,
                    n=cmp.n,
                    fmt="+.1f",
                    unit=" pts",
                )
            )
            notes.append(
                _paired_note(
                    label,
                    "answer F1",
                    f"{ciac_s.answer_f1:.3f}",
                    f"{baseline.answer_f1:.3f}",
                    diff=cmp.f1_diff,
                    low=cmp.f1_ci_low,
                    high=cmp.f1_ci_high,
                    significant=cmp.f1_significant,
                    n=cmp.n,
                    fmt="+.3f",
                )
            )

        if ciac_s.hallucination_rate != baseline.hallucination_rate:
            notes.append(
                f"Untested difference vs {label}: hallucination rate "
                f"{_fmt_pct(ciac_s.hallucination_rate)} vs {_fmt_pct(baseline.hallucination_rate)} "
                f"(n={ciac_s.unanswerable_count}, no paired test)."
            )

        if ciac_s.updated_fact_accuracy != baseline.updated_fact_accuracy:
            notes.append(
                f"Untested difference vs {label}: updated-fact accuracy "
                f"{_fmt_pct(ciac_s.updated_fact_accuracy)} vs "
                f"{_fmt_pct(baseline.updated_fact_accuracy)} "
                f"(n={ciac_s.updated_fact_count}, no paired test)."
            )

        if ciac_s.mean_prompt_tokens < baseline.mean_prompt_tokens:
            notes.append(
                f"Win vs {label}: prompt tokens {ciac_s.mean_prompt_tokens:.1f} "
                f"vs {baseline.mean_prompt_tokens:.1f} mean."
            )
        elif ciac_s.mean_prompt_tokens > baseline.mean_prompt_tokens:
            notes.append(
                f"Regression vs {label}: prompt tokens {ciac_s.mean_prompt_tokens:.1f} "
                f"vs {baseline.mean_prompt_tokens:.1f} mean."
            )

        if ciac_s.mean_llm_ttft_ms > baseline.mean_llm_ttft_ms and baseline.mean_llm_ttft_ms > 0:
            notes.append(
                f"Regression vs {label}: non-skipped LLM TTFT {ciac_s.mean_llm_ttft_ms:.1f} ms "
                f"vs {baseline.mean_llm_ttft_ms:.1f} ms."
            )
        elif ciac_s.mean_llm_ttft_ms < baseline.mean_llm_ttft_ms:
            notes.append(
                f"Win vs {label}: non-skipped LLM TTFT {ciac_s.mean_llm_ttft_ms:.1f} ms "
                f"vs {baseline.mean_llm_ttft_ms:.1f} ms."
            )

    if ciac_s.skipped_llm_count > 0:
        notes.append(
            f"ciac short-circuited {ciac_s.skipped_llm_count}/{ciac_s.total_questions} "
            "queries deterministically on evidence_status='none'."
        )
    return notes


def render_markdown_report(
    summaries: Sequence[ConditionSummary],
    *,
    config: dict[str, Any],
    results: Sequence[QuestionResult],
) -> str:
    """Render the Stage 3 summary Markdown report with honest wins/regressions notes."""
    split_val = config.get("split", "test")
    limit_val = config.get("limit")
    seed_val = config.get("seed", 42)
    header = (
        "| Condition | Answer Accuracy | Abstention Rate | Hallucination Rate | "
        "Updated-Fact Accuracy | Mean / p95 Prompt Tokens | "
        "Mean / p95 Read/Interpret (ms) | Mean / p95 TTFT All (ms) | "
        "Mean / p95 TTFT LLM-only (ms) | Skipped LLM |"
    ).replace("| Abstention Rate", "| Answer F1 | Abstention Rate", 1)
    comparisons = _paired_comparisons(results)
    lines: list[str] = [
        "# Stage 3 Proof Benchmark Report",
        "",
        f"- **Generated (UTC):** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Model:** `{config.get('model', 'unknown')}`",
        f"- **Embedder:** `{config.get('embedder', 'unknown')}`",
        f"- **Split / Limit / Seed:** `{split_val}` / `{limit_val}` / `{seed_val}`",
        "- **Scoring:** Strict exact match (normalized, headline) + token-F1 + "
        "explicit abstention check",
        "- **Significance:** paired answerable questions only; exact McNemar and seeded "
        "paired bootstrap (10,000 resamples, 95% CI). A win or regression is claimed only "
        "when the CI excludes zero.",
        *([f"- **Rescored from:** `{config['rescored_from']}` (no model run)"]
          if config.get("rescored_from") else []),
        "",
        "## Condition Comparison",
        "",
        header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.condition}` | "
            f"{_fmt_pct(s.answer_accuracy)} ({s.answerable_count}) | "
            f"{s.answer_f1:.3f} | "
            f"{_fmt_pct(s.abstention_rate)} ({s.unanswerable_count}) | "
            f"{_fmt_pct(s.hallucination_rate)} | "
            f"{_fmt_pct(s.updated_fact_accuracy)} ({s.updated_fact_count}) | "
            f"{s.mean_prompt_tokens:.1f} / {s.p95_prompt_tokens:.1f} | "
            f"{s.mean_interpret_ms:.2f} / {s.p95_interpret_ms:.2f} | "
            f"{s.mean_ttft_ms:.1f} / {s.p95_ttft_ms:.1f} | "
            f"{s.mean_llm_ttft_ms:.1f} / {s.p95_llm_ttft_ms:.1f} | "
            f"{s.skipped_llm_count} |"
        )

    if comparisons:
        lines.extend(
            [
                "",
                "## Paired Comparisons (answerable questions)",
                "",
                "| Candidate vs | n | EM diff (pts) [95% CI] | Only candidate / only baseline | "
                "McNemar p | F1 diff [95% CI] |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for c in comparisons:
            lines.append(
                f"| `{c.baseline}` | {c.n} | "
                f"{c.em_diff * 100.0:+.1f} [{c.em_ci_low * 100.0:+.1f}, "
                f"{c.em_ci_high * 100.0:+.1f}] | "
                f"{c.only_candidate} / {c.only_baseline} | {c.mcnemar_p:.3f} | "
                f"{c.f1_diff:+.3f} [{c.f1_ci_low:+.3f}, {c.f1_ci_high:+.3f}] |"
            )

    lines.extend(["", "## Honest Findings (Wins and Regressions)", ""])
    for note in _build_honest_observations(summaries, comparisons):
        lines.append(f"- {note}")

    if results:
        lines.extend(["", "## Sample Disagreements / Errors (First 10 Incorrect)", ""])
        wrong = [r for r in results if not r.correct][:10]
        if not wrong:
            lines.append("- None.")
        else:
            for r in wrong:
                pred = r.prediction.replace("\n", " ")[:100]
                lines.append(
                    f"- `{r.condition}` `{r.question_id}` ({r.category}): "
                    f"gold=`{r.gold_answer}` pred=`{pred}`"
                )
    lines.append("")
    return "\n".join(lines)


def build_json_report(
    summaries: Sequence[ConditionSummary],
    *,
    config: dict[str, Any],
    results: Sequence[QuestionResult],
) -> dict[str, Any]:
    """Build the structured JSON report artifact."""
    comparisons = _paired_comparisons(results)
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "summaries": [asdict(s) for s in summaries],
        "paired_comparisons": [asdict(c) for c in comparisons],
        "observations": _build_honest_observations(summaries, comparisons),
        "results": [asdict(r) for r in results],
    }


def _write_reports(
    summaries: Sequence[ConditionSummary],
    *,
    config: dict[str, Any],
    results: Sequence[QuestionResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "latest.md"
    json_path = output_dir / "latest.json"
    md_path.write_text(
        render_markdown_report(summaries, config=config, results=results), encoding="utf-8"
    )
    json_path.write_text(
        json.dumps(build_json_report(summaries, config=config, results=results), indent=2),
        encoding="utf-8",
    )
    return md_path, json_path


def rescore_report(source: Path, output_dir: Path) -> None:
    """Rebuild summaries, F1, and paired statistics from a stored JSON report (no model run)."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    results = [QuestionResult(**row) for row in payload["results"]]
    stored = [str(row["condition"]) for row in payload.get("summaries", [])]
    conditions = list(dict.fromkeys([*stored, *(r.condition for r in results)]))
    summaries = [
        summarize_results(name, [r for r in results if r.condition == name])
        for name in conditions
    ]
    config: dict[str, Any] = {**payload["config"], "rescored_from": source.name}
    md_path, json_path = _write_reports(
        summaries, config=config, results=results, output_dir=output_dir
    )
    print(f"Rescored {source.name}; wrote {md_path} and {json_path}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3 proof benchmark for ciac.")
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen3.5-4B-MLX-4bit",
        help="Model ID for MLX or OpenAI-compatible server.",
    )
    parser.add_argument(
        "--embedder",
        default="BAAI/bge-small-en-v1.5",
        help="fastembed model ID used by Plain RAG and ciac.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total evaluation questions across the selected split.",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--backend",
        choices=("mlx", "openai"),
        default="mlx",
        help="Inference backend: local Apple Silicon MLX or OpenAI-compatible HTTP.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="Base URL when --backend=openai (e.g. llama-server).",
    )
    parser.add_argument(
        "--context-budget",
        type=int,
        default=900,
        help="Context token budget for Plain RAG and ciac.",
    )
    parser.add_argument(
        "--raw-budget",
        type=int,
        default=3600,
        help="Context token budget for Baseline A Raw Truncation (4k window).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Top-k turns retrieved by Baseline B Plain RAG.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Dataset sampling seed.")
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Rebuild reports from a stored latest.json without loading a model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for latest.md and latest.json.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional custom dataset directory.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Stage 3 benchmark CLI and write Markdown and JSON artifacts."""
    args = _parse_args(argv)
    if args.rescore is not None:
        rescore_report(args.rescore, args.output_dir)
        return 0
    split: SplitName = args.split
    conversations = load_benchmark_suite(
        split=split,
        limit=args.limit,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    if not conversations:
        raise SystemExit("No benchmark conversations loaded.")

    tokenizer = ConservativeTokenizer()
    embedder = FastEmbedder(model_name=args.embedder)
    llm: LLMBackend
    openai_backend: OpenAICompatibleBackend | None = None
    if args.backend == "mlx":
        llm = MLXBackend(model_id=args.model)
    else:
        openai_backend = OpenAICompatibleBackend(model_id=args.model, base_url=args.base_url)
        llm = openai_backend

    try:
        raw_results: list[QuestionResult] = []
        rag_results: list[QuestionResult] = []
        ciac_results: list[QuestionResult] = []

        for conv in conversations:
            print(
                f"Evaluating {conv.conversation_id} ({len(conv.questions)} questions)...",
                flush=True,
            )
            raw_results.extend(
                run_raw_truncation(
                    conv, llm=llm, tokenizer=tokenizer, raw_budget=args.raw_budget
                )
            )
            rag_results.extend(
                run_plain_rag(
                    conv,
                    llm=llm,
                    embedder=embedder,
                    tokenizer=tokenizer,
                    context_budget=args.context_budget,
                    top_k=args.top_k,
                )
            )
            ciac_results.extend(
                run_ciac(
                    conv,
                    llm=llm,
                    embedder=embedder,
                    tokenizer=tokenizer,
                    context_budget=args.context_budget,
                )
            )
    finally:
        if openai_backend is not None:
            openai_backend.close()

    summaries = [
        summarize_results("baseline_a_raw_truncation", raw_results),
        summarize_results("baseline_b_plain_rag", rag_results),
        summarize_results("candidate_ciac", ciac_results),
    ]
    all_results = [*raw_results, *rag_results, *ciac_results]
    config: dict[str, Any] = {
        "model": args.model,
        "embedder": args.embedder,
        "backend": args.backend,
        "split": args.split,
        "limit": args.limit,
        "seed": args.seed,
        "context_budget": args.context_budget,
        "raw_budget": args.raw_budget,
        "top_k": args.top_k,
        "conversations": [c.conversation_id for c in conversations],
        "total_questions_per_condition": sum(len(c.questions) for c in conversations),
    }

    md_path, json_path = _write_reports(
        summaries, config=config, results=all_results, output_dir=args.output_dir
    )
    print(f"Wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
