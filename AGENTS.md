# ciac

Purpose: In-process Python library (`>=3.11`) that stores typed memory in SQLite (`FTS5` + `float32` vectors) or a custom `Store` backend and deterministically renders strict, token-budgeted, KV-cache-friendly context blocks for language models.

## Developer commands

- Environment setup (use Python 3.12 locally with `uv`): `uv sync --python 3.12`
- Full test suite: `uv run pytest -q`
- Single test file: `uv run pytest tests/test_store.py -q`
- Lint: `uv run ruff check .`
- Typecheck: `uv run mypy src tests`

CI runs `ruff`, `mypy src tests`, and `pytest -q` across Python `3.11`, `3.12`, and `3.13` via `.github/workflows/ci.yml`.

## Project agent runtime

This project keeps local agent evidence in `.agent-runtime/`. It is gitignored and never committed.

1. Read `.agent-runtime/PROTOCOL.md` before substantial work, and `.agent-runtime/INDEX.md` to find the active run.
2. The parent session owns the run record, `INDEX.md`, `STATUS.md`, and `HANDOFF.md`. A role owns only its own logbook and returns its output contract.
3. Resume from `.agent-runtime/INDEX.md`, the active run's `STATUS.md`, and the five-line **Resume here** block in its `RUN.md`. Compare the checkpoint with the real branch, HEAD, tree, and changed paths before you continue.
4. Record a check only when it ran. `NOT RUN` is a missing check, not a pass.
5. No secret, credential, personal data, raw environment output, product code, or copied repository in `.agent-runtime/`.
