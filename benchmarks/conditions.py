"""Condition runners: Baseline A (Raw Truncation), Baseline B (Plain RAG), and ciac."""

from __future__ import annotations

import time

import numpy as np

from benchmarks.adapters import LLMBackend
from benchmarks.dataset import BenchmarkConversation, BenchmarkTurn
from benchmarks.scoring import QuestionResult, score_prediction
from ciac import Ciac, IngestItem, InterpretPolicy, Tokenizer
from ciac.protocols import Embedder
from ciac.retrieval import compute_cosine_scores

SHARED_SYSTEM_INSTRUCTION = (
    "You are a precise memory QA assistant. Answer using only the provided context. "
    "Output only the short answer (a name, date, number, or short phrase, no full sentences). "
    "If the context does not contain the answer, reply exactly: I don't know."
)


def _format_qa_prompt(context_text: str, question: str) -> str:
    if context_text:
        return f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"
    return f"Context:\n(none)\n\nQuestion: {question}\nAnswer:"


def _clip_turns_from_oldest(
    turns: tuple[BenchmarkTurn, ...],
    *,
    tokenizer: Tokenizer,
    budget: int,
) -> str:
    kept: list[str] = []
    for turn in reversed(turns):
        trial = "\n".join([turn.text, *kept])
        if tokenizer.count_tokens(trial) <= budget:
            kept.insert(0, turn.text)
        else:
            break
    if not kept and turns and budget > 0:
        words = turns[-1].text.split()
        while words and tokenizer.count_tokens(" ".join(words)) > budget:
            words.pop(0)
        if words:
            kept.append(" ".join(words))
    return "\n".join(kept)


def run_raw_truncation(
    conversation: BenchmarkConversation,
    *,
    llm: LLMBackend,
    tokenizer: Tokenizer,
    raw_budget: int = 3600,
) -> list[QuestionResult]:
    """Baseline A: chronological turns stuffed into context window, oldest clipped."""
    context_text = _clip_turns_from_oldest(
        conversation.turns, tokenizer=tokenizer, budget=raw_budget
    )
    results: list[QuestionResult] = []
    for q in conversation.questions:
        user_prompt = _format_qa_prompt(context_text, q.question)
        gen = llm.generate(
            system_prompt=SHARED_SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            static_prefix="",
            max_tokens=48,
        )
        correct, abstained, hallucinated = score_prediction(q, gen.text)
        results.append(
            QuestionResult(
                question_id=q.question_id,
                conversation_id=conversation.conversation_id,
                category=q.category,
                sub_category=q.sub_category,
                condition="baseline_a_raw_truncation",
                question=q.question,
                gold_answer=q.answer,
                prediction=gen.text,
                correct=correct,
                abstained=abstained,
                hallucinated=hallucinated,
                prompt_tokens=gen.prompt_tokens,
                generation_tokens=gen.generation_tokens,
                interpret_ms=0.0,
                ttft_ms=gen.ttft_ms,
                total_ms=gen.total_ms,
            )
        )
    return results


def run_plain_rag(
    conversation: BenchmarkConversation,
    *,
    llm: LLMBackend,
    embedder: Embedder,
    tokenizer: Tokenizer,
    context_budget: int = 900,
    top_k: int = 8,
) -> list[QuestionResult]:
    """Baseline B: plain cosine top-k retrieval with no floor, RRF, caps, or abstention."""
    turn_texts = [t.text for t in conversation.turns]
    doc_vecs = embedder.embed_documents(turn_texts) if turn_texts else []
    candidates = [
        (turn.turn_id, np.asarray(vec, dtype=np.float32))
        for turn, vec in zip(conversation.turns, doc_vecs, strict=True)
    ]
    text_by_id = {turn.turn_id: turn.text for turn in conversation.turns}

    results: list[QuestionResult] = []
    for q in conversation.questions:
        t0 = time.perf_counter()
        q_vec = np.asarray(embedder.embed_query(q.question), dtype=np.float32)
        scores = compute_cosine_scores(q_vec, candidates)
        ranked_ids = [
            tid for tid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        ]

        chosen_lines: list[str] = []
        for tid in ranked_ids:
            line = text_by_id[tid]
            trial = "\n".join([*chosen_lines, line])
            if tokenizer.count_tokens(trial) <= context_budget:
                chosen_lines.append(line)

        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        context_text = "\n".join(chosen_lines)
        user_prompt = _format_qa_prompt(context_text, q.question)
        gen = llm.generate(
            system_prompt=SHARED_SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            static_prefix="",
            max_tokens=48,
        )
        correct, abstained, hallucinated = score_prediction(q, gen.text)
        results.append(
            QuestionResult(
                question_id=q.question_id,
                conversation_id=conversation.conversation_id,
                category=q.category,
                sub_category=q.sub_category,
                condition="baseline_b_plain_rag",
                question=q.question,
                gold_answer=q.answer,
                prediction=gen.text,
                correct=correct,
                abstained=abstained,
                hallucinated=hallucinated,
                prompt_tokens=gen.prompt_tokens,
                generation_tokens=gen.generation_tokens,
                interpret_ms=retrieve_ms,
                ttft_ms=gen.ttft_ms,
                total_ms=gen.total_ms + retrieve_ms,
            )
        )
    return results


def _ingest_conversation_to_ciac(
    client: Ciac,
    namespace: str,
    turns: tuple[BenchmarkTurn, ...],
) -> None:
    if not turns:
        return
    session_order: list[str] = []
    grouped: dict[str, list[BenchmarkTurn]] = {}
    for turn in turns:
        if turn.session_id not in grouped:
            session_order.append(turn.session_id)
            grouped[turn.session_id] = []
        grouped[turn.session_id].append(turn)

    for session_id in session_order:
        batch = grouped[session_id]
        items: list[IngestItem] = []
        for turn in batch:
            payload = (
                {"fact_key": turn.fact_key, "value": turn.fact_value or turn.text}
                if turn.fact_key is not None
                else {}
            )
            items.append(
                IngestItem(
                    id=turn.turn_id,
                    search_text=turn.text,
                    payload=payload,
                    kind="memory",
                    source_type="dialogue",
                    source_id=turn.session_id,
                    valid_from=turn.timestamp,
                )
            )
        client.ingest(
            namespace,
            items,
            kind="memory",
            deduplicate=True,
            now=batch[-1].timestamp,
        )


def run_ciac(
    conversation: BenchmarkConversation,
    *,
    llm: LLMBackend,
    embedder: Embedder,
    tokenizer: Tokenizer,
    context_budget: int = 900,
    policy: InterpretPolicy | None = None,
) -> list[QuestionResult]:
    """Candidate: full ciac write superseding + deterministic read path + abstention."""
    namespace = conversation.conversation_id
    latest_ts = conversation.turns[-1].timestamp if conversation.turns else None
    results: list[QuestionResult] = []

    with Ciac(":memory:", embedder=embedder, tokenizer=tokenizer, policy=policy) as client:
        _ingest_conversation_to_ciac(client, namespace, conversation.turns)

        for q in conversation.questions:
            interp = client.interpret(
                namespace,
                q.question,
                context_budget=context_budget,
                system_rules=(SHARED_SYSTEM_INSTRUCTION,),
                now=latest_ts,
            )

            if interp.evidence_status == "none":
                prediction = "I don't know"
                correct, abstained, hallucinated = score_prediction(q, prediction)
                results.append(
                    QuestionResult(
                        question_id=q.question_id,
                        conversation_id=conversation.conversation_id,
                        category=q.category,
                        sub_category=q.sub_category,
                        condition="candidate_ciac",
                        question=q.question,
                        gold_answer=q.answer,
                        prediction=prediction,
                        correct=correct,
                        abstained=abstained,
                        hallucinated=hallucinated,
                        prompt_tokens=0,
                        generation_tokens=0,
                        interpret_ms=interp.trace.elapsed_ms,
                        ttft_ms=0.0,
                        total_ms=interp.trace.elapsed_ms,
                        evidence_status=interp.evidence_status,
                        skipped_llm=True,
                    )
                )
                continue

            user_prompt = _format_qa_prompt(interp.dynamic_context, q.question)
            gen = llm.generate(
                system_prompt=interp.static_prefix,
                user_prompt=user_prompt,
                static_prefix=interp.static_prefix,
                max_tokens=48,
            )
            correct, abstained, hallucinated = score_prediction(q, gen.text)
            results.append(
                QuestionResult(
                    question_id=q.question_id,
                    conversation_id=conversation.conversation_id,
                    category=q.category,
                    sub_category=q.sub_category,
                    condition="candidate_ciac",
                    question=q.question,
                    gold_answer=q.answer,
                    prediction=gen.text,
                    correct=correct,
                    abstained=abstained,
                    hallucinated=hallucinated,
                    prompt_tokens=gen.prompt_tokens,
                    generation_tokens=gen.generation_tokens,
                    interpret_ms=interp.trace.elapsed_ms,
                    ttft_ms=gen.ttft_ms,
                    total_ms=gen.total_ms + interp.trace.elapsed_ms,
                    evidence_status=interp.evidence_status,
                    skipped_llm=False,
                )
            )
    return results
