# Stage 3 Proof Benchmark Report

- **Generated (UTC):** 2026-12-12 02:47:53 UTC
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit`
- **Embedder:** `BAAI/bge-small-en-v1.5`
- **Split / Limit / Seed:** `test` / `None` / `42`
- **Scoring:** Strict exact match (normalized, headline) + token-F1 + explicit abstention check
- **Significance:** paired answerable questions only; exact McNemar and seeded paired bootstrap (10,000 resamples, 95% CI). A win or regression is claimed only when the CI excludes zero.
- **Rescored from:** `latest.json` (no model run)

## Condition Comparison

| Condition | Answer Accuracy | Answer F1 | Abstention Rate | Hallucination Rate | Updated-Fact Accuracy | Mean / p95 Prompt Tokens | Mean / p95 Read/Interpret (ms) | Mean / p95 TTFT All (ms) | Mean / p95 TTFT LLM-only (ms) | Skipped LLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_a_raw_truncation` | 5.7% (70) | 0.142 | 70.0% (20) | 30.0% | 100.0% (15) | 3376.6 / 3894.8 | 0.00 / 0.00 | 3969.2 / 5274.5 | 3969.2 / 5274.5 | 0 |
| `baseline_b_plain_rag` | 14.3% (70) | 0.368 | 55.0% (20) | 45.0% | 100.0% (15) | 476.2 / 579.0 | 3.88 / 6.01 | 666.3 / 800.5 | 666.3 / 800.5 | 0 |
| `candidate_ciac` | 11.4% (70) | 0.363 | 60.0% (20) | 40.0% | 100.0% (15) | 417.0 / 484.0 | 9.84 / 16.00 | 527.0 / 620.7 | 527.0 / 620.7 | 0 |

## Paired Comparisons (answerable questions)

| Candidate vs | n | EM diff (pts) [95% CI] | Only candidate / only baseline | McNemar p | F1 diff [95% CI] |
|---|---:|---:|---:|---:|---:|
| `baseline_a_raw_truncation` | 70 | +5.7 [-1.4, +12.9] | 6 / 2 | 0.289 | +0.221 [+0.118, +0.323] |
| `baseline_b_plain_rag` | 70 | -2.9 [-8.6, +2.9] | 1 / 3 | 0.625 | -0.005 [-0.071, +0.055] |

## Honest Findings (Wins and Regressions)

- No detectable difference vs Baseline A (Raw Truncation): answer accuracy 11.4% vs 5.7% (paired +5.7 pts, 95% CI [-1.4, +12.9] pts, n=70).
- Win vs Baseline A (Raw Truncation): answer F1 0.363 vs 0.142 (paired +0.221, 95% CI [+0.118, +0.323], n=70).
- Untested difference vs Baseline A (Raw Truncation): hallucination rate 40.0% vs 30.0% (n=20, no paired test).
- Win vs Baseline A (Raw Truncation): prompt tokens 417.0 vs 3376.6 mean.
- Win vs Baseline A (Raw Truncation): non-skipped LLM TTFT 527.0 ms vs 3969.2 ms.
- No detectable difference vs Baseline B (Plain RAG): answer accuracy 11.4% vs 14.3% (paired -2.9 pts, 95% CI [-8.6, +2.9] pts, n=70).
- No detectable difference vs Baseline B (Plain RAG): answer F1 0.363 vs 0.368 (paired -0.005, 95% CI [-0.071, +0.055], n=70).
- Untested difference vs Baseline B (Plain RAG): hallucination rate 40.0% vs 45.0% (n=20, no paired test).
- Win vs Baseline B (Plain RAG): prompt tokens 417.0 vs 476.2 mean.
- Win vs Baseline B (Plain RAG): non-skipped LLM TTFT 527.0 ms vs 666.3 ms.

## Sample Disagreements / Errors (First 10 Incorrect)

- `baseline_a_raw_truncation` `conv-26-qa-2` (answerable): gold=`Psychology, counseling certification` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-8` (answerable): gold=`The week before 9 June 2023` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-9` (answerable): gold=`The week before 9 June 2023` pred=`13 September, 2023 and 13 October, 2023`
- `baseline_a_raw_truncation` `conv-26-qa-10` (answerable): gold=`4 years` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-12` (answerable): gold=`10 years ago` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-14` (answerable): gold=`Likely no` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-15` (answerable): gold=`pottery, camping, painting, swimming` pred=`pottery, painting, camping`
- `baseline_a_raw_truncation` `conv-26-qa-18` (answerable): gold=`beach, mountains, forest` pred=`Grand Canyon`
- `baseline_a_raw_truncation` `conv-26-qa-20` (answerable): gold=`5 July 2023` pred=`I don't know.`
- `baseline_a_raw_truncation` `conv-26-qa-27` (answerable): gold=`LIkely no; though she likes reading, she wants to be a counselor` pred=`No`
