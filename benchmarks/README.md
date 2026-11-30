# Stage 3 Proof Benchmark

This directory tests `ciac` against two baselines on one local `<4B` / `4B` language model (`mlx-community/Qwen3.5-4B-MLX-4bit` via Apple Silicon MLX, or an OpenAI-compatible server such as `llama-server`):

1. **Baseline A — Raw Truncation (`baseline_a_raw_truncation`):** Chronological turns stuffed into a 4k context window (`3600` context token budget), clipping oldest turns.
2. **Baseline B — Plain RAG (`baseline_b_plain_rag`):** Standard top-k cosine retrieval (`k=8`, `900` token budget) without relevance gating, RRF, per-kind caps, KV-cache prefix split, or abstention.
3. **Candidate — `ciac` (`candidate_ciac`):** Full `ciac` deterministic ingestion (`fact_key` superseding) and read path (`interpret()`, RRF + relevance floor, KV-cache `static_prefix` / `dynamic_context` split, and deterministic abstention on `evidence_status == "none"`).

## Setup

Install the optional `benchmark` dependency group (kept out of core package dependencies):

```sh
uv sync --group benchmark --python 3.12
```

## Dataset Slice (`benchmarks/data/slice_manifest.json`)

- **LoCoMo:** Pinned seed `42` over `locomo10.json` (downloaded automatically on first run and verified by SHA-256).
  - `dev` split: `conv-30` (15 answerable + 5 adversarial/unanswerable = 20 items).
  - `test` split: `conv-26` and `conv-41` (35 answerable + 10 adversarial/unanswerable each = 90 LoCoMo items).
- **Updated Facts (`benchmarks/data/updated_facts.json`):** 3 multi-session conversations with 15 updated-fact questions testing superseding.

## CLI Usage

Run the full pinned `test` split (105 questions per condition) on Apple Silicon MLX:

```sh
uv run python -m benchmarks.run_benchmark \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --embedder BAAI/bge-small-en-v1.5
```

Quick smoke run capped to 10 questions:

```sh
uv run python -m benchmarks.run_benchmark \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --embedder BAAI/bge-small-en-v1.5 \
  --limit 10
```

Using a local `llama.cpp` (`llama-server`) OpenAI-compatible endpoint:

```sh
uv run python -m benchmarks.run_benchmark \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3.5-4b \
  --embedder BAAI/bge-small-en-v1.5
```

Generated artifacts are written to `benchmarks/results/latest.md` and `benchmarks/results/latest.json`.
