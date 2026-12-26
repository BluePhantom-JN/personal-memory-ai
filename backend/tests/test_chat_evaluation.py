"""Tests for Phase 3 Experiment 1 (no RAG) vs Experiment 2 (with RAG) evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

from app.intelligence.evaluate import main as eval_main


def test_phase3_synthetic_experiment_1_vs_2(tmp_path: Path):
    dataset_path = tmp_path / "response_test.jsonl"
    exp1_path = tmp_path / "experiment_1_no_rag.jsonl"
    exp2_path = tmp_path / "experiment_2_with_rag.jsonl"
    report_path = tmp_path / "chat_eval_report.json"

    report = eval_main(
        [
            "--synthetic",
            "--generate-dataset",
            str(dataset_path),
            "--exp1-out",
            str(exp1_path),
            "--exp2-out",
            str(exp2_path),
            "--report-out",
            str(report_path),
            "--embedding-backend",
            "local_fallback",
            "--provider",
            "local_fallback",
        ]
    )

    assert dataset_path.is_file()
    assert exp1_path.is_file()
    assert exp2_path.is_file()
    assert report_path.is_file()

    assert report["ai_generated"] is True
    assert report["memory_type"] == "generated"
    exp1 = report["experiments"]["experiment_1_no_rag"]
    exp2 = report["experiments"]["experiment_2_with_rag"]

    assert exp1["use_rag"] is False
    assert exp2["use_rag"] is True
    assert exp2["grounded_rate"] > exp1["grounded_rate"]
    assert exp2["citation_coverage"] > exp1["citation_coverage"]
    assert exp2["abstention_accuracy"] == 1.0
    assert exp2["identity_disclosure_rate"] == 1.0
    assert exp2["ai_label_coverage"] == 1.0

    # Verify JSONL rows exist and carry AI-generated tags
    exp2_rows = [json.loads(line) for line in exp2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(exp2_rows) == report["total_cases"]
    assert all(row["ai_generated"] is True and row["memory_type"] == "generated" for row in exp2_rows)
