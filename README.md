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

## Stage 1 Usage

```python
from ciac import Ciac, Record

with Ciac("ciac.db") as client:
    client.store.put_records(
        [
            Record(
                id="rule-1",
                namespace="chat",
                kind="rule",
                search_text="Answer with verified facts only.",
                pinned=True,
            ),
            Record(
                id="mem-1",
                namespace="chat",
                kind="memory",
                search_text="Jay prefers black espresso.",
            ),
        ]
    )

    result = client.interpret("chat", "What coffee does Jay drink?", context_budget=400)
    print(result.static_prefix)
    print(result.dynamic_context)
    print(result.evidence_status, result.trace.total_tokens)
```

## Optional Custom Database Integration

- Implement the `Store` protocol (`Ciac(store=my_store)`) to back `ciac` with Postgres, SQLAlchemy, or another database.
- Call `interpret_records(query, records, ...)` to apply RRF ranking, relevance gating, token budgeting, and KV-cache formatting directly on records fetched by your application.
