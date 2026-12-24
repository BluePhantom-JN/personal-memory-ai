"""Unit tests for tools/audio_validator using synthetic tmp_path fixtures."""

from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
_VALIDATOR_APP_PATH = REPO_ROOT / "tools" / "audio_validator" / "app.py"
_SPEC = importlib.util.spec_from_file_location("audio_validator_app", _VALIDATOR_APP_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_validator_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_validator_module)
create_app = _validator_module.create_app


def _write_silence_wav(path: Path, seconds: float = 2.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(seconds * sr))


def test_audio_validator_flow(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    wav_path = audio_dir / "call_01.wav"
    _write_silence_wav(wav_path, seconds=3.0)

    jsonl_path = tmp_path / "pilot_asr_comparison.jsonl"
    rows = [
        {
            "conversation_id": "conv_0001",
            "segment_id": "conv_0001_seg_0001",
            "source_file": "call_01.wav",
            "speaker_raw": "SPEAKER_00",
            "speaker": "",
            "start": 0.2,
            "end": 1.2,
            "detected_language": "ta",
            "whisper_text": "வணக்கம்",
            "indic_text": "வணக்கம்",
            "text_original": "",
            "verified": False,
        },
        {
            "conversation_id": "conv_0001",
            "segment_id": "conv_0001_seg_0002",
            "source_file": "call_01.wav",
            "speaker_raw": "SPEAKER_01",
            "speaker": "",
            "start": 1.3,
            "end": 2.3,
            "detected_language": "en",
            "whisper_text": "Hello",
            "indic_text": "",
            "text_original": "",
            "verified": False,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    client = TestClient(create_app(jsonl_path=jsonl_path, audio_dirs=[audio_dir]))

    # 1. State loads cleanly
    state = client.get("/api/state").json()
    assert state["total"] == 2
    assert "call_01.wav" in state["audio_available"]
    assert state["missing_audio"] == []

    # 2. Audio clip endpoint returns valid WAV bytes
    clip_res = client.get("/api/audio-clip", params={"file": "call_01.wav", "start": 0.2, "end": 1.2, "pad": 0.1})
    assert clip_res.status_code == 200
    assert clip_res.headers["content-type"] == "audio/wav"
    assert clip_res.content[:4] == b"RIFF"

    # 3. Create custom speaker name
    sp_res = client.post("/api/speakers", json={"name": "Appa"})
    assert sp_res.status_code == 200
    assert "Appa" in sp_res.json()["speakers"]

    # 4. Apply per-recording speaker mapping
    map_res = client.post(
        "/api/mapping",
        json={
            "source_file": "call_01.wav",
            "mapping": {"SPEAKER_00": "mother", "SPEAKER_01": "Appa"},
            "apply_to_segments": True,
        },
    )
    assert map_res.status_code == 200
    assert map_res.json()["updated_segments"] == 2

    # 5. Update and verify one segment
    seg_res = client.post(
        "/api/segment",
        json={
            "segment_id": "conv_0001_seg_0001",
            "text_original": "வணக்கம்",
            "verified": True,
        },
    )
    assert seg_res.status_code == 200
    assert seg_res.json()["verified_count"] == 1

    # 6. Verified JSONL written to disk
    out_file = tmp_path / "pilot_asr_verified.jsonl"
    assert out_file.exists()
    saved_rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert saved_rows[0]["speaker"] == "mother"
    assert saved_rows[0]["verified"] is True
    assert saved_rows[1]["speaker"] == "Appa"
