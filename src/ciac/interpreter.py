"""Deterministic KV-cache-ordered context renderers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ciac.types import RawBufferItem, Record


def _format_scalar(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _format_kv(payload: Mapping[str, Any]) -> str:
    return " ".join(f"{k}={_format_scalar(v)}" for k, v in sorted(payload.items()))


class CompactInterpreter:
    """Compact key-value micro-format renderer tuned for <4B models."""

    @property
    def profile(self) -> str:
        return "compact"

    def format_static(
        self,
        *,
        system_rules: Sequence[str],
        pinned_records: Sequence[Record],
    ) -> str:
        lines: list[str] = []
        if system_rules:
            lines.append("[RULES]")
            lines.extend(f"- {rule}" for rule in system_rules)
        if pinned_records:
            lines.append("[PINNED]")
            sorted_pinned = sorted(pinned_records, key=lambda r: (r.kind, r.id))
            lines.extend(self.format_record(rec) for rec in sorted_pinned)
        return "\n".join(lines)

    def format_record(self, record: Record) -> str:
        prefix = f"[{record.kind}:{record.id}]"
        kv = _format_kv(record.payload) if record.payload else ""
        if record.search_text and kv:
            return f"{prefix} {record.search_text} | {kv}"
        if record.search_text:
            return f"{prefix} {record.search_text}"
        if kv:
            return f"{prefix} {kv}"
        return prefix

    def format_buffer_item(self, item: RawBufferItem) -> str:
        return f"[recent:{item.kind}:{item.id}] {item.content}"

    def join_dynamic(
        self,
        *,
        record_blocks: Sequence[tuple[str, str]],
        buffer_blocks: Sequence[str],
    ) -> str:
        lines: list[str] = []
        if record_blocks:
            lines.append("[CONTEXT]")
            lines.extend(block for _, block in record_blocks)
        if buffer_blocks:
            lines.append("[RECENT]")
            lines.extend(buffer_blocks)
        return "\n".join(lines)


class VerboseInterpreter:
    """Markdown-formatted renderer for larger models or human debugging."""

    @property
    def profile(self) -> str:
        return "verbose"

    def format_static(
        self,
        *,
        system_rules: Sequence[str],
        pinned_records: Sequence[Record],
    ) -> str:
        sections: list[str] = []
        if system_rules:
            sections.append("## System Rules\n" + "\n".join(f"- {r}" for r in system_rules))
        if pinned_records:
            sorted_pinned = sorted(pinned_records, key=lambda r: (r.kind, r.id))
            rec_lines = "\n".join(self.format_record(rec) for rec in sorted_pinned)
            sections.append(f"## Pinned Context\n{rec_lines}")
        return "\n".join(sections)

    def format_record(self, record: Record) -> str:
        base = f"- **{record.kind}** (`{record.id}`): {record.search_text}".rstrip()
        if record.payload:
            return f"{base} ({_format_kv(record.payload)})"
        return base

    def format_buffer_item(self, item: RawBufferItem) -> str:
        return f"- **recent ({item.kind}, `{item.id}`)**: {item.content}"

    def join_dynamic(
        self,
        *,
        record_blocks: Sequence[tuple[str, str]],
        buffer_blocks: Sequence[str],
    ) -> str:
        sections: list[str] = []
        if record_blocks:
            lines = "\n".join(block for _, block in record_blocks)
            sections.append(f"## Retrieved Context\n{lines}")
        if buffer_blocks:
            lines = "\n".join(buffer_blocks)
            sections.append(f"## Recent Buffer\n{lines}")
        return "\n".join(sections)
