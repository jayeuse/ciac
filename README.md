# ciac

`ciac` (Context Interpreter and Compiler) is an in-process Python library (`>=3.11`) that compiles raw inputs into typed memory and renders token-budgeted, KV-cache-friendly context blocks for language models.

`SQLiteStore` (`sqlite3` + `FTS5` + `float32` NumPy cosine) is the built-in default store. You can also plug in your own database through the `Store` protocol or run the stateless `interpret_records(...)` helper directly on pre-fetched rows.

## Installation and Development

1. Sync dependencies with Python 3.12:
   ```sh
   uv sync --python 3.12
   ```
2. Run tests, lint, and type checks:
   ```sh
   uv run pytest -q
   uv run ruff check .
   uv run mypy src tests
   ```

## Read Path (`interpret`)

```python
from ciac import Ciac, IngestItem

with Ciac("ciac.db") as client:
    client.ingest(
        "chat",
        [
            IngestItem(
                id="rule-1",
                search_text="Answer with verified facts only.",
                kind="rule",
                pinned=True,
            ),
            IngestItem(
                search_text="Jay prefers black espresso.",
                payload={"fact_key": "coffee", "value": "espresso"},
                kind="memory",
            ),
        ],
    )

    result = client.interpret("chat", "What coffee does Jay drink?", context_budget=400)
    print(result.static_prefix)
    print(result.dynamic_context)
    print(result.evidence_status, result.trace.total_tokens)
```

## Write Path (`ingest`, `buffer`, `compile`, `rebuild_embeddings`)

1. **Deterministic ingestion (`ingest`):** Chunk optional long documents (`chunk=True`), deduplicate by `fact_key` or `(subject, predicate)`, supersede changed facts atomically, and batch-embed without LLM calls.
2. **Short-term buffer + async compaction (`buffer` and `await compile`):** Write raw turns with `client.buffer(...)` for instant visibility in `interpret()`. Run `await client.compile(...)` in the background with a `CompactorLLM` to emit Pydantic-validated `ADD`, `UPDATE`, or `IGNORE` operations. If compaction fails or times out, `compile()` stores a `raw_fallback` record so no data is lost.
3. **Safe re-indexing (`rebuild_embeddings`):** Re-embed active records in batches when `embedder.model_id` changes without re-running compaction.

```python
# Synchronous buffer write (immediately readable by interpret())
client.buffer("chat", "I switched to matcha today.")

# Asynchronous compaction with a CompactorLLM provider
compile_result = await client.compile("chat")

# Re-index active records after switching embedding models
rebuild_result = client.rebuild_embeddings("chat", only_mismatched=True)
```

## Optional Custom Database Integration

- Implement the `Store` protocol (`Ciac(store=my_store)`) to back `ciac` with Postgres, SQLAlchemy, or another database.
- Call `interpret_records(query, records, ...)` to apply RRF ranking, relevance gating, token budgeting, and KV-cache formatting directly on records fetched by your application.
