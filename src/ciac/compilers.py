"""Deterministic RuleCompiler and chunking helpers (Stage 2 write path)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ciac.types import IngestItem, Record


def extract_record_key(payload: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Extract canonical deduplication key (`fact_key` or `(subject, predicate)`)."""
    if "fact_key" in payload:
        return ("fact_key", str(payload["fact_key"]))
    if "subject" in payload and "predicate" in payload:
        return ("triple", str(payload["subject"]), str(payload["predicate"]))
    return None


def chunk_text(
    text: str,
    *,
    max_chars: int = 800,
    overlap_chars: int = 80,
) -> list[str]:
    """Deterministically split long text into overlapping chunks along natural boundaries."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    while start < total_len:
        end = min(total_len, start + max_chars)
        if end < total_len:
            midpoint = start + max(1, (end - start) // 2)
            split_at = -1
            for sep in ("\n\n", "\n", " "):
                pos = cleaned.rfind(sep, midpoint, end)
                if pos != -1:
                    split_at = pos
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        next_start = max(start + 1, end - overlap_chars)
        while next_start < total_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def _normalize_ingest_item(item: IngestItem | str | Mapping[str, Any]) -> IngestItem:
    if isinstance(item, IngestItem):
        return item
    if isinstance(item, str):
        return IngestItem(search_text=item)
    raw_text = item.get("search_text") or item.get("text") or item.get("content") or ""
    raw_payload = item.get("payload")
    payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
    return IngestItem(
        search_text=str(raw_text),
        payload=payload,
        id=str(item["id"]) if item.get("id") is not None else None,
        kind=str(item["kind"]) if item.get("kind") is not None else None,
        importance=float(item.get("importance", 0.5)),
        pinned=bool(item.get("pinned", False)),
        source_type=str(item.get("source_type", "")),
        source_id=str(item.get("source_id", "")),
        valid_from=item.get("valid_from"),
        valid_until=item.get("valid_until"),
    )


class RuleCompiler:
    """Zero-LLM deterministic compiler for knowledge documents and structured events."""

    def __init__(
        self,
        *,
        chunk_max_chars: int = 800,
        chunk_overlap_chars: int = 80,
    ) -> None:
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    def compile_items(
        self,
        namespace: str,
        items: Sequence[IngestItem | str | Mapping[str, Any]],
        *,
        default_kind: str = "knowledge",
        chunk: bool = False,
        now: datetime | None = None,
    ) -> list[Record]:
        now_dt = now if now is not None else datetime.now(UTC)
        now_dt = now_dt.replace(tzinfo=UTC) if now_dt.tzinfo is None else now_dt.astimezone(UTC)

        records: list[Record] = []
        for raw_item in items:
            item = _normalize_ingest_item(raw_item)
            item_kind = item.kind if item.kind is not None else default_kind
            pieces = (
                chunk_text(
                    item.search_text,
                    max_chars=self.chunk_max_chars,
                    overlap_chars=self.chunk_overlap_chars,
                )
                if chunk
                else ([item.search_text.strip()] if item.search_text.strip() else [])
            )
            total = len(pieces)
            for idx, piece in enumerate(pieces):
                payload = dict(item.payload)
                if total > 1:
                    payload["chunk_index"] = idx
                    payload["chunk_total"] = total
                    if "fact_key" in payload:
                        payload["fact_key"] = f"{payload['fact_key']}#chunk-{idx}"
                    rec_id = (
                        f"{item.id}::chunk-{idx}" if item.id is not None else str(uuid.uuid4())
                    )
                else:
                    rec_id = item.id if item.id is not None else str(uuid.uuid4())

                records.append(
                    Record(
                        id=rec_id,
                        namespace=namespace,
                        kind=item_kind,
                        search_text=piece,
                        payload=payload,
                        importance=item.importance,
                        pinned=item.pinned,
                        version=1,
                        supersedes_id=None,
                        source_type=item.source_type,
                        source_id=item.source_id,
                        embedding_model="",
                        schema_version=1,
                        valid_from=item.valid_from,
                        valid_until=item.valid_until,
                        created_at=now_dt,
                        updated_at=now_dt,
                    )
                )
        return records
