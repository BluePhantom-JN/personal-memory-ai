"""Tests for the Phase 1 -> Phase 2 transcript hand-off."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ingestion.dataset_validator import validate_curated_dir
from app.ingestion.text_processor import main as text_main
from app.ingestion.transcript_exporter import load_rows, main
from app.memory.loader import load_curated_dataset

CALL_A = "100(100)_20240512213015.wav"
CALL_B = "200(200)_20240601080000.wav"


def _row(idx: int, source: str = CALL_A, conv: str = "conv_0001", **extra) -> dict:
    return {
        "conversation_id": conv,
        "segment_id": f"{conv}_seg_{idx:04d}",
        "source_file": source,
        "speaker_raw": f"SPEAKER_0{idx % 2}",
        "speaker": "mother" if idx % 2 else "son",
        "start": float(idx * 2),
        "end": float(idx * 2 + 1),
        "indic_text": "draft",
        "text_original": "சரி ok",
        "verified": True,
        **extra,
    }


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_pilot_and_batch_export_loads_into_phase_2(tmp_path: Path, capsys):
    pilot = _write(
        tmp_path / "pilot_asr_verified.jsonl",
        [
            _row(1),
            _row(2, verified=False, text_original=""),
            _row(3, rejected=True),
            _row(4, speaker=""),
            _row(5, text_original=" "),
            _row(6),
        ],
    )
    # An older batch file reuses conv_0001 for another call and repeats the pilot call unreviewed.
    batch = _write(
        tmp_path / "batch_transcripts_verified.jsonl",
        [_row(1, CALL_B), _row(2, CALL_B), _row(1, CALL_A, "conv_0002", verified=False)],
    )
    out = tmp_path / "curated"
    args = ["--input", str(pilot), "--input", str(batch), "--out-dir", str(out)]
    main(args)
    summary = json.loads(capsys.readouterr().out)
    assert summary["exported_segments"] == 4
    assert summary["partly_reviewed_conversations"] == 1
    assert summary["skipped"] == {"not_verified": 1, "rejected": 1, "no_speaker": 1, "no_transcript": 1}

    segments = _read(out / "speaker_segments.jsonl")
    assert [s["turn_index"] for s in segments] == [0, 5, 0, 1]
    assert (segments[0]["date"], segments[0]["time"]) == ("2024-05-12", "21:30:15")
    assert segments[0]["language"] == "ta-en"
    assert validate_curated_dir(out, show_progress=False)["speaker_segments.jsonl"]["errors"] == []

    conversations, loaded, _, _ = load_curated_dataset(out, show_progress=False)
    assert [c["conversation_id"] for c in conversations] == ["conv_0001", "batch_conv_0001"]
    assert [c["verified"] for c in conversations] == [False, True]
    assert len(loaded) == 4

    with pytest.raises(SystemExit):
        main(args)
    main([*args, "--overwrite"])


def test_better_reviewed_copy_of_a_recording_wins(tmp_path: Path):
    pilot = _write(tmp_path / "pilot_asr_verified.jsonl", [_row(1, verified=False)])
    batch = _write(tmp_path / "batch_transcripts_verified.jsonl", [_row(1)])
    assert [r["segment_id"] for r in load_rows([pilot, batch])] == ["batch_conv_0001_seg_0001"]


def test_skip_list(tmp_path: Path):
    pilot = _write(
        tmp_path / "pilot_asr_verified.jsonl", [_row(1), _row(2), _row(1, CALL_B, "conv_0002")]
    )
    target = tmp_path / "skip_files.txt"
    main(["--input", str(pilot), "--skip-list", str(target)])
    assert target.read_text(encoding="utf-8").splitlines() == [CALL_A, CALL_B]


def test_loader_rejects_clashing_conversation_ids(tmp_path: Path):
    _write(tmp_path / "speaker_segments.jsonl", [_row(1), _row(1, CALL_B)])
    with pytest.raises(ValueError, match="conv_0001"):
        load_curated_dataset(tmp_path, show_progress=False)


@pytest.mark.parametrize("name, warns", [("Amma", False), ("Wrong", True)])
def test_whatsapp_warns_when_mother_is_not_matched(tmp_path: Path, monkeypatch, capsys, name, warns):
    (tmp_path / "chat.txt").write_text("12/05/24, 9:30 pm - Amma: Hi\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--raw-text", str(tmp_path), "--out-dir", str(tmp_path / "out"), "--mother-name", name],
    )
    text_main()
    assert ("WARNING" in capsys.readouterr().err) is warns
