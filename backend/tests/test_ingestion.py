"""Unit tests for Phase 1 ingestion modules using temporary synthetic fixtures."""

import json
from pathlib import Path

import pytest

from app.ingestion.dataset_validator import (
    validate_memories,
    validate_segments,
    validate_voice_dataset,
)
from app.ingestion import text_processor
from app.ingestion.inventory import build_inventory
from app.ingestion.text_processor import detect_language, parse_whatsapp_file


def test_detect_language():
    assert detect_language("சாப்பிட்டாயா?") == "ta"
    assert detect_language("Did you reach safely?") == "en"
    assert detect_language("இன்று interview எப்படி போச்சு?") == "ta-en"
    assert detect_language("12345 :)") == "unknown"


def test_parse_whatsapp_android_and_ios(tmp_path: Path):
    android_chat = tmp_path / "android.txt"
    android_chat.write_text(
        "\n".join(
            [
                "12/05/24, 9:30 pm - Messages and calls are end-to-end encrypted.",
                "12/05/24, 9:31 pm - Amma: சாப்பிட்டாயா?",
                "12/05/24, 9:32 pm - Aravind: Yes Amma, just finished.",
                "Still preparing for tomorrow interview.",
                "12/05/24, 9:33 pm - Amma: <Media omitted>",
                "12/05/24, 9:34 pm - Amma: நல்லா பண்ணு, don't worry.",
            ]
        ),
        encoding="utf-8",
    )
    conv, segs = parse_whatsapp_file(
        android_chat,
        conversation_id="wa_0001",
        mother_name="Amma",
        son_name="Aravind",
    )
    assert conv["language"] == "ta-en"
    assert conv["message_count"] == 3
    assert segs[0]["speaker"] == "mother"
    assert segs[0]["language"] == "ta"
    assert segs[1]["speaker"] == "son"
    assert "tomorrow interview" in segs[1]["text_original"]
    assert segs[2]["language"] == "ta-en"

    ios_chat = tmp_path / "ios.txt"
    ios_chat.write_text(
        "[12/05/24, 9:31:00 PM] Amma: Take care\n[12/05/24, 9:32:00 PM] Aravind: Ok Amma\n",
        encoding="utf-8",
    )
    ios_conv, ios_segs = parse_whatsapp_file(ios_chat, "wa_0002", mother_name="Amma", son_name="Aravind")
    assert ios_conv["message_count"] == 2
    assert ios_segs[0]["speaker"] == "mother"


def test_build_inventory_detects_duplicates(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    text_dir = tmp_path / "text"
    audio_dir.mkdir()
    text_dir.mkdir()
    (text_dir / "a.txt").write_text("hello world\n", encoding="utf-8")
    (text_dir / "b.txt").write_text("hello world\n", encoding="utf-8")

    records, summary = build_inventory(audio_dir, text_dir)
    assert len(records) == 2
    assert summary["duplicate_count"] == 1
    assert summary["text_file_count"] == 2


def test_validators():
    seg_report = validate_segments(
        [
            {
                "conversation_id": "conv_0001",
                "segment_id": "seg_0001",
                "speaker": "mother",
                "start": 1.0,
                "end": 4.5,
                "text_original": "சாப்பிட்டாயா?",
                "language": "ta",
                "verified": True,
            }
        ]
    )
    assert seg_report["errors"] == []
    assert seg_report["verified_count"] == 1

    mem_report = validate_memories(
        [
            {
                "memory_id": "mem_0001",
                "category": "career",
                "description": "Encouraged preparing calmly for the interview.",
                "memory_type": "verified",
            }
        ]
    )
    assert mem_report["errors"] == []

    voice_report = validate_voice_dataset(
        [
            {
                "source_file": "call_01.wav",
                "speaker": "mother",
                "start": 0.0,
                "end": 120.0,
                "text_original": "Sample clean speech",
                "overlapping": False,
            },
            {
                "source_file": "call_01.wav",
                "speaker": "mother",
                "start": 125.0,
                "end": 135.0,
                "text_original": "Overlapped speech",
                "overlapping": True,
            },
        ]
    )
    assert voice_report["errors"] == []
    assert voice_report["mother_clean_minutes"] == 2.0


@pytest.mark.parametrize(
    ("flags", "speakers", "warns"),
    [
        (["--mother-name", "Contact A", "--son-name", "Contact B"], ["mother", "son"], False),
        (
            ["--primary-speaker", "sister", "--primary-name", "contact a",
             "--counterpart-speaker", "brother", "--counterpart-name", "Contact B"],
            ["brother", "sister"],
            False,
        ),
        (["--primary-speaker", "sister", "--primary-name", "Nobody"], ["Contact A", "Contact B"], True),
    ],
)  # fmt: skip
def test_whatsapp_cli_labels_either_persona(tmp_path, monkeypatch, capsys, flags, speakers, warns):
    chats = tmp_path / "chats"
    chats.mkdir()
    (chats / "chat.txt").write_text(
        "12/05/24, 9:30 pm - Contact A: Hello\n12/05/24, 9:31 pm - Contact B: Hi\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv", ["text_processor", "--raw-text", str(chats), "--out-dir", str(out), *flags]
    )
    text_processor.main()
    row = json.loads((out / "whatsapp_conversations.jsonl").read_text(encoding="utf-8"))
    assert row["speakers"] == speakers
    err = capsys.readouterr().err
    assert ("no messages are labelled 'sister'" in err) == warns
