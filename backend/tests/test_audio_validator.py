"""Unit tests for tools/audio_validator using synthetic tmp_path fixtures."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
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
guess_speakers = _validator_module.guess_speakers
pitch_values = _validator_module.pitch_values


def _write_silence_wav(path: Path, seconds: float = 2.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(seconds * sr))


def _sample_rows() -> list[dict]:
    return [
        {
            "conversation_id": "conv_0001",
            "segment_id": "conv_0001_seg_0001",
            "source_file": "call_01.wav",
            "speaker_raw": "SPEAKER_00",
            "speaker": "",
            "start": 0.2,
            "end": 1.2,
            "overlapping": False,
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
            "end": 3.5,
            "overlapping": True,
            "detected_language": "en",
            "whisper_text": "Hello there",
            "indic_text": "Hello",
            "text_original": "",
            "verified": False,
        },
        {
            "conversation_id": "conv_0002",
            "segment_id": "conv_0002_seg_0001",
            "source_file": "call_02.wav",
            "speaker_raw": "SPEAKER_00",
            "speaker": "",
            "start": 0.1,
            "end": 2.4,
            "overlapping": False,
            "detected_language": "ta",
            "whisper_text": "",
            "indic_text": "சாப்பிட்டீங்களா",
            "text_original": "",
            "verified": False,
        },
    ]


def test_audio_validator_flow(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    wav_path = audio_dir / "call_01.wav"
    _write_silence_wav(wav_path, seconds=4.0)

    jsonl_path = tmp_path / "pilot_asr_comparison.jsonl"
    rows = _sample_rows()[:2]
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    client = TestClient(create_app(jsonl_path=jsonl_path, audio_dirs=[audio_dir]))

    # 1. State loads cleanly
    state = client.get("/api/state").json()
    assert state["total"] == 2
    assert "call_01.wav" in state["audio_available"]
    assert state["missing_audio"] == []

    # 2. Audio clip endpoint returns valid WAV bytes and uses private caching
    clip_res = client.get("/api/audio-clip", params={"file": "call_01.wav", "start": 0.2, "end": 1.2, "pad": 0.1})
    assert clip_res.status_code == 200
    assert clip_res.headers["content-type"] == "audio/wav"
    assert clip_res.content[:4] == b"RIFF"
    assert "max-age=" in clip_res.headers["cache-control"]

    # Second hit should serve identical cached bytes
    clip_res_2 = client.get("/api/audio-clip", params={"file": "call_01.wav", "start": 0.2, "end": 1.2, "pad": 0.1})
    assert clip_res_2.status_code == 200
    assert clip_res_2.content == clip_res.content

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
    assert seg_res.json()["file_verified_count"] == 1
    assert seg_res.json()["file_total"] == 2

    # 6. Verified JSONL written to disk
    out_file = tmp_path / "pilot_asr_verified.jsonl"
    assert out_file.exists()
    saved_rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert saved_rows[0]["speaker"] == "mother"
    assert saved_rows[0]["verified"] is True
    assert saved_rows[1]["speaker"] == "Appa"


def test_audio_validator_bootstrap_pagination_and_bulk(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    _write_silence_wav(audio_dir / "call_01.wav", seconds=4.0)

    jsonl_path = tmp_path / "batch_transcripts.jsonl"
    rows = _sample_rows()
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    app = create_app(jsonl_path=jsonl_path, audio_dirs=[audio_dir])
    client = TestClient(app)

    # Bootstrap returns lightweight summaries without full segments array
    boot = client.get("/api/bootstrap").json()
    assert "segments" not in boot
    assert "audio_available" not in boot
    assert boot["total"] == 3
    assert boot["verified_count"] == 0
    assert boot["missing_audio"] == ["call_02.wav"]
    assert len(boot["file_summaries"]) == 2
    call_01 = next(s for s in boot["file_summaries"] if s["source_file"] == "call_01.wav")
    assert call_01["total"] == 2
    assert call_01["samples"]["SPEAKER_00"][0]["segment_id"] == "conv_0001_seg_0001"

    # Filtered & paginated segments queries
    clean_only = client.get("/api/segments", params={"overlapping": "clean", "limit": 10}).json()
    assert clean_only["total_matching"] == 2
    assert all(not r["overlapping"] for r in clean_only["items"])

    search_hit = client.get("/api/segments", params={"q": "சாப்பிட்டீங்களா"}).json()
    assert search_hit["total_matching"] == 1
    assert search_hit["items"][0]["segment_id"] == "conv_0002_seg_0001"

    paged = client.get("/api/segments", params={"offset": 1, "limit": 1}).json()
    assert paged["total_matching"] == 3
    assert len(paged["items"]) == 1
    assert paged["items"][0]["segment_id"] == "conv_0001_seg_0002"

    # No-op segment patch should not rewrite the file mtime
    out_file = tmp_path / "batch_transcripts_verified.jsonl"
    assert not out_file.exists()
    noop_res = client.post(
        "/api/segment",
        json={"segment_id": "conv_0001_seg_0001", "text_original": "", "verified": False},
    )
    assert noop_res.status_code == 200
    assert not out_file.exists()

    # Bulk fill blank drafts from indic_text keeps verified=False
    fill_res = client.post(
        "/api/bulk-fill-drafts",
        json={"source_file": "call_01.wav", "field": "indic_text"},
    ).json()
    assert fill_res["updated_count"] == 2
    assert out_file.exists()
    saved_after_fill = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert saved_after_fill[0]["text_original"] == "வணக்கம்"
    assert saved_after_fill[0]["verified"] is False
    assert saved_after_fill[1]["text_original"] == "Hello"
    assert saved_after_fill[2]["text_original"] == ""

    # Batch update verifies multiple rows in a single write
    batch_res = client.post(
        "/api/segments/batch",
        json={
            "updates": [
                {"segment_id": "conv_0001_seg_0001", "speaker": "mother", "verified": True},
                {"segment_id": "conv_0002_seg_0001", "text_original": "சாப்பிட்டீங்களா", "verified": True},
            ]
        },
    ).json()
    assert batch_res["updated_count"] == 2
    assert batch_res["verified_count"] == 2
    final_rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert final_rows[0]["verified"] is True
    assert final_rows[2]["verified"] is True
    assert final_rows[2]["text_original"] == "சாப்பிட்டீங்களா"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_opening_asr_file_keeps_earlier_reviews(tmp_path: Path) -> None:
    source = tmp_path / "batch_transcripts.jsonl"
    out_file = tmp_path / "batch_transcripts_verified.jsonl"
    _write_jsonl(source, _sample_rows()[:2])
    client = TestClient(create_app(jsonl_path=source, audio_dirs=[tmp_path]))
    client.post("/api/segment", json={"segment_id": "conv_0001_seg_0001", "text_original": "சரி", "verified": True})

    # The batch file grows between sessions; either path opens the merged data.
    _write_jsonl(source, _sample_rows())
    for path in (source, out_file):
        client = TestClient(create_app(jsonl_path=path, audio_dirs=[tmp_path]))
        overview = client.get("/api/overview").json()
        assert (overview["total"], overview["verified"], overview["warning"]) == (3, 1, "")
    client.post("/api/segment", json={"segment_id": "conv_0002_seg_0001", "rejected": True})
    saved = _read_jsonl(out_file)
    assert saved[0]["text_original"] == "சரி" and saved[0]["verified"] is True
    assert saved[2]["rejected"] is True
    assert _read_jsonl(source) == _sample_rows()


def test_unmatched_reviews_are_backed_up(tmp_path: Path) -> None:
    source = tmp_path / "batch_transcripts.jsonl"
    rows = _sample_rows()
    _write_jsonl(tmp_path / "batch_transcripts_verified.jsonl", [{**rows[0], "text_original": "old", "verified": True}])
    _write_jsonl(source, [{**rows[0], "end": 1.9}])
    client = TestClient(create_app(jsonl_path=source, audio_dirs=[tmp_path]))
    overview = client.get("/api/overview").json()
    assert overview["verified"] == 0 and "1 reviewed clips" in overview["warning"]
    client.post("/api/segment", json={"segment_id": rows[0]["segment_id"], "speaker": "son"})
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 1 and _read_jsonl(backups[0])[0]["text_original"] == "old"


def test_mapping_keeps_hand_labels_and_can_be_swapped(tmp_path: Path) -> None:
    source = tmp_path / "pilot_asr_comparison.jsonl"
    base = _sample_rows()[0]
    _write_jsonl(source, [
        {**base, "segment_id": "a"},
        {**base, "segment_id": "b", "speaker": "son"},
        {**base, "segment_id": "c", "speaker_raw": "SPEAKER_01"},
    ])
    client = TestClient(create_app(jsonl_path=source, audio_dirs=[tmp_path]))

    def apply(first: str, second: str) -> tuple[dict, list[str]]:
        res = client.post("/api/mapping", json={
            "source_file": "call_01.wav", "mapping": {"SPEAKER_00": first, "SPEAKER_01": second},
        }).json()
        return res, [r["speaker"] for r in _read_jsonl(tmp_path / "pilot_asr_verified.jsonl")]

    res, speakers = apply("mother", "Appa")
    assert speakers == ["mother", "son", "Appa"] and res["kept_segments"] == 1
    assert apply("Appa", "mother")[1] == ["Appa", "son", "mother"]


def test_review_queues_and_reject(tmp_path: Path) -> None:
    source = tmp_path / "pilot_asr_comparison.jsonl"
    base = {k: v for k, v in _sample_rows()[0].items() if k != "overlapping"}
    rows = [
        {**base, "segment_id": "voice", "speaker": "mother", "start": 0.0, "end": 4.0},
        {**base, "segment_id": "short", "speaker": "mother", "start": 5.0, "end": 5.5},
        {**base, "segment_id": "son", "speaker": "son", "speaker_raw": "SPEAKER_01", "start": 6.0, "end": 10.0},
        {**base, "segment_id": "clash", "speaker": "mother", "start": 9.0, "end": 13.0},
    ]
    _write_jsonl(source, rows)
    client = TestClient(create_app(jsonl_path=source, audio_dirs=[tmp_path]))
    queues = client.get("/api/overview").json()["queues"]
    # Pilot files have no overlap flag, so "son" and "clash" are found to overlap from their times.
    assert [queues[q]["todo"] for q in ("voice", "speech", "all")] == [1, 1, 4]
    segments = client.get("/api/recording", params={"file": "call_01.wav"}).json()["segments"]
    assert segments[0]["queues"] == ["voice", "speech", "all"] and segments[1]["queues"] == ["all"]

    client.post("/api/segment", json={"segment_id": "voice", "verified": True})
    client.post("/api/segment", json={"segment_id": "voice", "rejected": True})
    overview = client.get("/api/overview").json()
    assert (overview["verified"], overview["rejected"]) == (0, 1)
    assert client.get("/api/recordings", params={"queue": "voice"}).json() == []


def test_main_queue_keeps_long_clips_with_normal_text(tmp_path: Path) -> None:
    source = tmp_path / "batch_transcripts.jsonl"
    base = {**_sample_rows()[0], "speaker": "mother", "whisper_text": "", "indic_text": "a" * 60}
    rows = [
        {**base, "segment_id": "main", "start": 0.0, "end": 6.0},
        {**base, "segment_id": "brief", "start": 10.0, "end": 14.0},
        {**base, "segment_id": "empty", "start": 20.0, "end": 26.0, "indic_text": ""},
        {**base, "segment_id": "garbled", "start": 30.0, "end": 36.0, "indic_text": "a" * 200},
        {**base, "segment_id": "son", "start": 40.0, "end": 46.0, "speaker": "son"},
        {**base, "segment_id": "overlap", "start": 50.0, "end": 56.0, "overlapping": True},
    ]
    _write_jsonl(source, rows)
    client = TestClient(create_app(jsonl_path=source, audio_dirs=[tmp_path]))

    def in_main() -> list[str]:
        segments = client.get("/api/recording", params={"file": "call_01.wav"}).json()["segments"]
        return [s["segment_id"] for s in segments if "main" in s["queues"]]

    assert in_main() == ["main"]
    # Shortening the text during review must not drop the clip from the queue.
    client.post("/api/segment", json={"segment_id": "main", "text_original": "a", "verified": True})
    assert in_main() == ["main"]
    assert client.get("/api/recordings", params={"queue": "main"}).json()[0]["done"] == 1


def test_pitch_guess(tmp_path: Path) -> None:
    wav = tmp_path / "tone.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setparams((1, 2, 16000, 0, "NONE", ""))
        for hz in (280, 160):
            wf.writeframes(b"".join(
                struct.pack("<h", int(9000 * math.sin(2 * math.pi * hz * n / 16000))) for n in range(16000)
            ))
    for span, hz in (((0.0, 1.0), 280), ((1.0, 2.0), 160)):
        values = sorted(pitch_values(wav, [span]))
        assert abs(values[len(values) // 2] - hz) < 6

    clear = guess_speakers({"A": 280.0, "B": 160.0})
    assert clear["A"]["speaker"] == "mother" and clear["B"]["speaker"] == "son"
    assert clear["A"]["confident"] and clear["B"]["confident"]
    assert not guess_speakers({"A": 280.0, "B": 260.0})["B"]["confident"]
    assert guess_speakers({"A": None}) == {}
