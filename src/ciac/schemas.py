"""Pydantic v2 structured-output schemas for Stage 2 async LLM compaction."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def extract_json_text(raw: str) -> str:
    """Strip optional markdown code fences around a JSON payload."""
    stripped = raw.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


class CompactionOp(BaseModel):
    """Atomic compaction operation emitted by CompactorLLM."""

    op: Literal["ADD", "UPDATE", "IGNORE"]
    target_id: str | None = None
    search_text: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    kind: str | None = None
    reason: str = ""

    @model_validator(mode="after")
    def _validate_op_fields(self) -> CompactionOp:
        if self.op in ("ADD", "UPDATE") and (not self.search_text or not self.search_text.strip()):
            raise ValueError(f"{self.op} op requires non-empty search_text.")
        if self.op == "UPDATE" and (not self.target_id or not self.target_id.strip()):
            raise ValueError("UPDATE op requires non-empty target_id.")
        return self


class CompactionPlan(BaseModel):
    """Default structured response schema containing atomic compaction operations."""

    ops: list[CompactionOp] = Field(default_factory=list)
