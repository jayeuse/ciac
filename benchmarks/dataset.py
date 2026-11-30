"""Pinned dataset loader for LoCoMo slice and updated-fact evaluations."""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

SplitName = Literal["dev", "test", "all"]
QuestionCategory = Literal["answerable", "unanswerable", "updated_fact"]

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True, slots=True)
class BenchmarkTurn:
    """Single chronological dialogue or event turn in a benchmark conversation."""

    turn_id: str
    session_id: str
    timestamp: datetime
    speaker: str
    text: str
    fact_key: str | None = None
    fact_value: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkQuestion:
    """Single QA evaluation item tied to a benchmark conversation."""

    question_id: str
    conversation_id: str
    split: Literal["dev", "test"]
    category: QuestionCategory
    sub_category: str
    question: str
    answer: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BenchmarkConversation:
    """Conversation timeline paired with its evaluation questions."""

    conversation_id: str
    split: Literal["dev", "test"]
    turns: tuple[BenchmarkTurn, ...]
    questions: tuple[BenchmarkQuestion, ...]


def parse_locomo_timestamp(raw: str) -> datetime:
    """Parse a LoCoMo session timestamp string into a UTC-aware datetime."""
    cleaned = " ".join(raw.strip().split())
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%I:%M %p on %d %B %Y",
        "%d %B, %Y",
    ):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    iso_parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    return iso_parsed.astimezone(UTC) if iso_parsed.tzinfo else iso_parsed.replace(tzinfo=UTC)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_locomo_file(locomo_cfg: dict[str, Any], data_dir: Path) -> Path:
    target = data_dir / str(locomo_cfg["filename"])
    if not target.exists():
        url = str(locomo_cfg["url"])
        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, target)
    expected_sha = str(locomo_cfg.get("sha256", "")).strip()
    if expected_sha:
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"LoCoMo checksum mismatch for {target}: expected {expected_sha}, got {actual_sha}"
            )
    return target


def _extract_locomo_turns(conv_id: str, conv_blob: dict[str, Any]) -> tuple[BenchmarkTurn, ...]:
    session_nums: list[int] = []
    for key in conv_blob:
        if key.startswith("session_") and not key.endswith("_date_time"):
            suffix = key.split("_", maxsplit=1)[1]
            if suffix.isdigit():
                session_nums.append(int(suffix))
    turns: list[BenchmarkTurn] = []
    for num in sorted(session_nums):
        session_key = f"session_{num}"
        date_raw = str(conv_blob.get(f"{session_key}_date_time", "")).strip()
        ts = parse_locomo_timestamp(date_raw) if date_raw else datetime(2023, 1, 1, tzinfo=UTC)
        session_items = conv_blob.get(session_key, [])
        for idx, item in enumerate(session_items):
            speaker = str(item.get("speaker", "Unknown")).strip()
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            dia_id = str(item.get("dia_id", f"S{num}:{idx + 1}"))
            date_prefix = f"[{date_raw}] " if date_raw else ""
            turns.append(
                BenchmarkTurn(
                    turn_id=f"{conv_id}-{dia_id}",
                    session_id=session_key,
                    timestamp=ts,
                    speaker=speaker,
                    text=f"{date_prefix}{speaker}: {text}",
                )
            )
    return tuple(turns)


def _sample_locomo_questions(
    conv_id: str,
    split: Literal["dev", "test"],
    qa_items: list[dict[str, Any]],
    *,
    answerable_target: int,
    unanswerable_target: int,
    rng: random.Random,
) -> tuple[BenchmarkQuestion, ...]:
    by_cat: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, item in enumerate(qa_items):
        cat = int(item.get("category", 0))
        by_cat[cat].append((idx, item))

    chosen_answerable: list[tuple[int, dict[str, Any]]] = []
    ans_cats = [c for c in (1, 2, 3, 4) if by_cat.get(c)]
    for cat in ans_cats:
        rng.shuffle(by_cat[cat])
    round_idx = 0
    while len(chosen_answerable) < answerable_target and any(by_cat[c] for c in ans_cats):
        cat = ans_cats[round_idx % len(ans_cats)]
        if by_cat[cat]:
            cand_idx, cand = by_cat[cat].pop(0)
            ans_text = str(cand.get("answer", "")).strip()
            if ans_text:
                chosen_answerable.append((cand_idx, cand))
        round_idx += 1

    unans_pool = list(by_cat.get(5, []))
    rng.shuffle(unans_pool)
    chosen_unans = unans_pool[:unanswerable_target]

    selected: list[BenchmarkQuestion] = []
    for qa_idx, item in sorted(chosen_answerable, key=lambda x: x[0]):
        selected.append(
            BenchmarkQuestion(
                question_id=f"{conv_id}-qa-{qa_idx}",
                conversation_id=conv_id,
                split=split,
                category="answerable",
                sub_category=f"locomo_cat_{item.get('category', 0)}",
                question=str(item["question"]).strip(),
                answer=str(item["answer"]).strip(),
                evidence=tuple(str(e) for e in item.get("evidence", [])),
            )
        )
    for qa_idx, item in sorted(chosen_unans, key=lambda x: x[0]):
        selected.append(
            BenchmarkQuestion(
                question_id=f"{conv_id}-qa-{qa_idx}",
                conversation_id=conv_id,
                split=split,
                category="unanswerable",
                sub_category="locomo_cat_5_adversarial",
                question=str(item["question"]).strip(),
                answer="",
                evidence=tuple(str(e) for e in item.get("evidence", [])),
            )
        )
    return tuple(selected)


def _load_updated_fact_conversations(path: Path) -> list[BenchmarkConversation]:
    raw_list: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    conversations: list[BenchmarkConversation] = []
    for entry in raw_list:
        conv_id = str(entry["conversation_id"])
        split: Literal["dev", "test"] = "dev" if entry.get("split") == "dev" else "test"
        turns = tuple(
            BenchmarkTurn(
                turn_id=str(t["turn_id"]),
                session_id=str(t["session_id"]),
                timestamp=parse_locomo_timestamp(str(t["timestamp"])),
                speaker=str(t["speaker"]),
                text=f"[{t['timestamp']}] {t['speaker']}: {t['text']}",
                fact_key=str(t["fact_key"]) if t.get("fact_key") is not None else None,
                fact_value=str(t["fact_value"]) if t.get("fact_value") is not None else None,
            )
            for t in entry["turns"]
        )
        questions = tuple(
            BenchmarkQuestion(
                question_id=str(q["question_id"]),
                conversation_id=conv_id,
                split=split,
                category="updated_fact",
                sub_category="updated_fact",
                question=str(q["question"]),
                answer=str(q["answer"]),
            )
            for q in entry["questions"]
        )
        conversations.append(
            BenchmarkConversation(
                conversation_id=conv_id,
                split=split,
                turns=turns,
                questions=questions,
            )
        )
    return conversations


def _apply_question_limit(
    conversations: list[BenchmarkConversation], limit: int | None
) -> list[BenchmarkConversation]:
    if limit is None:
        return conversations
    if limit <= 0:
        return []
    remaining = limit
    capped: list[BenchmarkConversation] = []
    for conv in conversations:
        if remaining <= 0:
            break
        take = conv.questions[:remaining]
        if take:
            capped.append(
                BenchmarkConversation(
                    conversation_id=conv.conversation_id,
                    split=conv.split,
                    turns=conv.turns,
                    questions=take,
                )
            )
            remaining -= len(take)
    return capped


def load_benchmark_suite(
    *,
    split: SplitName = "test",
    limit: int | None = None,
    seed: int = 42,
    data_dir: Path | None = None,
) -> list[BenchmarkConversation]:
    """Load the pinned LoCoMo slice and updated-fact conversations."""
    base_dir = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    manifest_path = base_dir / "slice_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    locomo_cfg: dict[str, Any] = manifest["locomo"]
    effective_seed = seed if seed != 42 else int(manifest.get("seed", 42))
    rng = random.Random(effective_seed)

    locomo_path = _ensure_locomo_file(locomo_cfg, base_dir)
    locomo_raw: list[dict[str, Any]] = json.loads(locomo_path.read_text(encoding="utf-8"))
    by_sample_id = {str(item["sample_id"]): item for item in locomo_raw}

    conversations: list[BenchmarkConversation] = []
    dev_ids = [str(cid) for cid in locomo_cfg.get("dev_conversations", ())]
    test_ids = [str(cid) for cid in locomo_cfg.get("test_conversations", ())]

    if split in ("dev", "all"):
        dev_counts = locomo_cfg["dev_per_conv"]
        for cid in dev_ids:
            blob = by_sample_id[cid]
            conversations.append(
                BenchmarkConversation(
                    conversation_id=cid,
                    split="dev",
                    turns=_extract_locomo_turns(cid, blob["conversation"]),
                    questions=_sample_locomo_questions(
                        cid,
                        "dev",
                        blob["qa"],
                        answerable_target=int(dev_counts["answerable"]),
                        unanswerable_target=int(dev_counts["unanswerable"]),
                        rng=rng,
                    ),
                )
            )

    if split in ("test", "all"):
        test_counts = locomo_cfg["test_per_conv"]
        for cid in test_ids:
            blob = by_sample_id[cid]
            conversations.append(
                BenchmarkConversation(
                    conversation_id=cid,
                    split="test",
                    turns=_extract_locomo_turns(cid, blob["conversation"]),
                    questions=_sample_locomo_questions(
                        cid,
                        "test",
                        blob["qa"],
                        answerable_target=int(test_counts["answerable"]),
                        unanswerable_target=int(test_counts["unanswerable"]),
                        rng=rng,
                    ),
                )
            )

    updated_path = base_dir / str(manifest["updated_facts_file"])
    for conv in _load_updated_fact_conversations(updated_path):
        if split == "all" or conv.split == split:
            conversations.append(conv)

    return _apply_question_limit(conversations, limit)
