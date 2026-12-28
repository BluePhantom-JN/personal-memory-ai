"""Tests for the evaluation dashboard endpoint."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api.deps import get_chat_settings
from app.core.config import Settings
from app.main import app

MODE = {
    "recall_at_5": 0.8,
    "mrr": 0.7,
    "answerable_count": 10,
    "unanswerable_count": 0,
    "unanswerable_abstention_rate": 0.0,
}
EXPERIMENT = {
    "answerable_cases": 3,
    "unanswerable_cases": 1,
    "identity_cases": 0,
    "grounded_rate": 1.0,
    "expected_source_hit_rate": 0.5,
    "abstention_accuracy": 0.0,
    "identity_disclosure_rate": 0.0,
    "ungrounded_claim_rate": 0.25,
    "avg_latency_ms": 1500.0,
}
RETRIEVAL = {"total_questions": 10, "top_k": 5, "indexed_points": 42, "modes": {"hybrid": MODE}}
CHAT = {
    "provider": "local_fallback",
    "model": "test-model",
    "total_cases": 4,
    "experiments": {"experiment_1_no_rag": EXPERIMENT, "experiment_2_with_rag": EXPERIMENT},
}
VOICE = {
    "synthetic_mode": True,
    "benchmark": {
        "total_sentences": 2,
        "passed_sentences": 1,
        "by_language": {"ta": {"total": 2, "passed": 1, "avg_latency_sec": 0.5}},
        "rubric_summary": {"rated_sentences": 0, "dimensions": {"naturalness": None}},
        "items": [{"text": "SECRET SENTENCE", "backend": "local_fallback"}],
    },
}


@pytest.fixture
def results(tmp_path: Path):
    app.dependency_overrides[get_chat_settings] = lambda: Settings(evaluation_dir=tmp_path)

    def fetch() -> dict:
        response = TestClient(app).get("/api/v1/evaluation/results")
        assert response.status_code == 200
        return response.json()

    yield fetch
    app.dependency_overrides.pop(get_chat_settings, None)


def _save(folder: Path, name: str, data: dict, modified: int = 1_700_000_000) -> None:
    path = folder / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (modified, modified))


def test_reports_are_grouped_by_kind_without_private_text(tmp_path: Path, results):
    _save(tmp_path, "mother_retrieval_report", RETRIEVAL)
    _save(tmp_path, "chat_eval_report", CHAT)
    _save(tmp_path, "voice_eval_report", VOICE)
    (tmp_path / "mother_retrieval_test.jsonl").write_text("{}", encoding="utf-8")

    body = results()

    assert body["retrieval"][0]["persona_id"] == "mother"
    assert body["retrieval"][0]["modes"][0]["recall_at_5"] == 0.8
    assert body["chat"][0]["persona_id"] is None
    assert [e["experiment"] for e in body["chat"][0]["experiments"]] == list(CHAT["experiments"])
    assert body["voice"][0]["synthetic"] is True
    assert body["voice"][0]["backends"] == ["local_fallback"]
    assert body["unreadable"] == []
    assert "SECRET SENTENCE" not in json.dumps(body)


def test_a_rate_without_questions_is_null_but_a_real_zero_is_kept(tmp_path: Path, results):
    _save(tmp_path, "retrieval_report", RETRIEVAL)
    _save(tmp_path, "chat_report", CHAT)

    body = results()

    assert body["retrieval"][0]["modes"][0]["abstention_rate"] is None
    experiment = body["chat"][0]["experiments"][0]
    assert experiment["identity_disclosure_rate"] is None
    assert experiment["abstention_accuracy"] == 0.0


def test_newest_report_comes_first(tmp_path: Path, results):
    _save(tmp_path, "a_report", RETRIEVAL, modified=1_700_000_000)
    _save(tmp_path, "b_report", RETRIEVAL, modified=1_700_000_500)

    assert [r["name"] for r in results()["retrieval"]] == ["b_report", "a_report"]


def test_broken_files_are_named_and_do_not_hide_the_rest(tmp_path: Path, results):
    _save(tmp_path, "good_report", RETRIEVAL)
    _save(tmp_path, "empty_modes_report", {"modes": {}})
    _save(tmp_path, "other_report", {"hello": 1})
    (tmp_path / "cut_report.json").write_text('{"modes": ', encoding="utf-8")
    (tmp_path / "list_report.json").write_text("[]", encoding="utf-8")

    body = results()

    assert [r["name"] for r in body["retrieval"]] == ["good_report"]
    assert body["unreadable"] == ["cut_report", "empty_modes_report", "list_report", "other_report"]


def test_missing_folder_gives_empty_lists(tmp_path: Path):
    app.dependency_overrides[get_chat_settings] = lambda: Settings(evaluation_dir=tmp_path / "none")
    try:
        body = TestClient(app).get("/api/v1/evaluation/results").json()
    finally:
        app.dependency_overrides.pop(get_chat_settings, None)
    assert body == {"retrieval": [], "chat": [], "voice": [], "unreadable": []}
