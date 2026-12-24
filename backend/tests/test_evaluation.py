"""Black-box acceptance tests for Phase 2 retrieval evaluation harness."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from app.core.config import Settings
from app.memory.evaluate import (
    build_synthetic_benchmark_corpus,
    evaluate_retrieval,
    generate_synthetic_eval_questions,
    load_eval_dataset,
    write_eval_dataset,
)
from app.memory.memory_manager import MemoryManager


def _in_memory_eval_manager() -> MemoryManager:
    cfg = Settings(
        embedding_backend="local_fallback",
        embedding_dense_dim=1024,
    )
    return MemoryManager.from_settings(cfg, use_in_memory=True)


def test_generate_synthetic_eval_questions_counts_and_categories():
    questions = generate_synthetic_eval_questions()
    assert 50 <= len(questions) <= 100
    assert len(questions) == 60

    counts = Counter(q.language for q in questions)
    assert counts == {"ta": 15, "en": 15, "ta-en": 15, "unanswerable": 15}

    for q in questions:
        assert q.query.strip()
        if q.language == "unanswerable":
            assert q.answerable is False
        else:
            assert q.answerable is True
            assert q.expected_conversation_ids or q.expected_segment_ids


def test_evaluate_retrieval_fails_fast_on_empty_corpus():
    mgr = _in_memory_eval_manager()
    try:
        questions = generate_synthetic_eval_questions()
        with pytest.raises(ValueError, match="empty corpus"):
            evaluate_retrieval(mgr, questions)
    finally:
        mgr.close()


def test_evaluate_retrieval_hybrid_outperforms_dense_and_keyword():
    mgr = _in_memory_eval_manager()
    try:
        conversations, segments, memories = build_synthetic_benchmark_corpus()
        mgr.ingest_dataset(
            conversations=conversations,
            segments=segments,
            memories=memories,
        )
        questions = generate_synthetic_eval_questions()

        report = evaluate_retrieval(
            mgr,
            questions,
            top_k=5,
            modes=("hybrid", "dense", "keyword"),
        )
        assert report["total_questions"] == 60
        assert report["indexed_points"] > 0

        modes = report["modes"]
        comp = report["comparison"]
        assert comp["hybrid_beats_dense_recall"] is True
        assert comp["hybrid_beats_dense_mrr"] is True
        assert comp["hybrid_beats_keyword_recall"] is True
        assert comp["hybrid_beats_keyword_mrr"] is True

        assert modes["hybrid"]["recall_at_5"] > modes["dense"]["recall_at_5"]
        assert modes["hybrid"]["mrr"] > modes["dense"]["mrr"]
        assert modes["hybrid"]["recall_at_5"] > modes["keyword"]["recall_at_5"]
        assert modes["hybrid"]["mrr"] > modes["keyword"]["mrr"]
        assert modes["hybrid"]["unanswerable_abstention_rate"] == 1.0
    finally:
        mgr.close()


def test_eval_dataset_jsonl_round_trip(tmp_path: Path):
    questions = generate_synthetic_eval_questions()
    out_path = tmp_path / "retrieval_test.jsonl"
    written = write_eval_dataset(out_path, questions)
    assert written == out_path
    assert out_path.exists()

    loaded = load_eval_dataset(out_path)
    assert len(loaded) == len(questions)
    assert [q.model_dump() for q in loaded] == [q.model_dump() for q in questions]
