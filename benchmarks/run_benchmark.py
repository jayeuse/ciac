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
from benchmarks.scoring import ConditionSummary, QuestionResult, summarize_results
from ciac.tokenizer import ConservativeTokenizer


def _fmt_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _build_honest_observations(summaries: Sequence[ConditionSummary]) -> list[str]:
    by_name = {s.condition: s for s in summaries}
    ciac_s = by_name.get("candidate_ciac")
    raw_s = by_name.get("baseline_a_raw_truncation")
    rag_s = by_name.get("baseline_b_plain_rag")
    if ciac_s is None:
        return ["Only partial condition summaries were supplied."]

    notes: list[str] = []
    pairs = (
        ("Baseline A (Raw Truncation)", raw_s),
        ("Baseline B (Plain RAG)", rag_s),
    )
    for label, baseline in pairs:
        if baseline is None:
            continue
        if ciac_s.answer_accuracy > baseline.answer_accuracy:
            notes.append(
                f"Win vs {label}: answer accuracy {_fmt_pct(ciac_s.answer_accuracy)} "
                f"vs {_fmt_pct(baseline.answer_accuracy)}."
            )
        elif ciac_s.answer_accuracy < baseline.answer_accuracy:
            notes.append(
                f"Regression vs {label}: answer accuracy {_fmt_pct(ciac_s.answer_accuracy)} "
                f"vs {_fmt_pct(baseline.answer_accuracy)}."
            )
        else:
            notes.append(
                f"Tie vs {label}: answer accuracy {_fmt_pct(ciac_s.answer_accuracy)}."
            )

        if ciac_s.hallucination_rate < baseline.hallucination_rate:
            notes.append(
                f"Win vs {label}: hallucination rate {_fmt_pct(ciac_s.hallucination_rate)} "
                f"vs {_fmt_pct(baseline.hallucination_rate)}."
            )
        elif ciac_s.hallucination_rate > baseline.hallucination_rate:
            notes.append(
                f"Regression vs {label}: hallucination rate {_fmt_pct(ciac_s.hallucination_rate)} "
                f"vs {_fmt_pct(baseline.hallucination_rate)}."
            )

        if ciac_s.updated_fact_accuracy > baseline.updated_fact_accuracy:
            notes.append(
                f"Win vs {label}: updated-fact accuracy {_fmt_pct(ciac_s.updated_fact_accuracy)} "
                f"vs {_fmt_pct(baseline.updated_fact_accuracy)}."
            )
        elif ciac_s.updated_fact_accuracy < baseline.updated_fact_accuracy:
            ciac_upd = _fmt_pct(ciac_s.updated_fact_accuracy)
            base_upd = _fmt_pct(baseline.updated_fact_accuracy)
            notes.append(
                f"Regression vs {label}: updated-fact accuracy {ciac_upd} vs {base_upd}."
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
    )
    lines: list[str] = [
        "# Stage 3 Proof Benchmark Report",
        "",
        f"- **Generated (UTC):** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Model:** `{config.get('model', 'unknown')}`",
        f"- **Embedder:** `{config.get('embedder', 'unknown')}`",
        f"- **Split / Limit / Seed:** `{split_val}` / `{limit_val}` / `{seed_val}`",
        "- **Scoring:** Strict exact match (normalized) + explicit abstention check",
        "",
        "## Condition Comparison",
        "",
        header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.condition}` | "
            f"{_fmt_pct(s.answer_accuracy)} ({s.answerable_count}) | "
            f"{_fmt_pct(s.abstention_rate)} ({s.unanswerable_count}) | "
            f"{_fmt_pct(s.hallucination_rate)} | "
            f"{_fmt_pct(s.updated_fact_accuracy)} ({s.updated_fact_count}) | "
            f"{s.mean_prompt_tokens:.1f} / {s.p95_prompt_tokens:.1f} | "
            f"{s.mean_interpret_ms:.2f} / {s.p95_interpret_ms:.2f} | "
            f"{s.mean_ttft_ms:.1f} / {s.p95_ttft_ms:.1f} | "
            f"{s.mean_llm_ttft_ms:.1f} / {s.p95_llm_ttft_ms:.1f} | "
            f"{s.skipped_llm_count} |"
        )

    lines.extend(["", "## Honest Findings (Wins and Regressions)", ""])
    for note in _build_honest_observations(summaries):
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
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "summaries": [asdict(s) for s in summaries],
        "observations": _build_honest_observations(summaries),
        "results": [asdict(r) for r in results],
    }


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

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "latest.md"
    json_path = output_dir / "latest.json"

    md_path.write_text(
        render_markdown_report(summaries, config=config, results=all_results),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(build_json_report(summaries, config=config, results=all_results), indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
