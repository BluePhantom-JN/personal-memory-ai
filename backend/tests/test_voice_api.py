"""Black-box acceptance tests for Phase 4 FastAPI voice endpoints."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from pathlib import Path
import struct
import wave

from fastapi.testclient import TestClient
import pytest

from app.api.deps import get_voice_settings
from app.core.config import Settings
from app.main import app
from app.voice.audio_utils import inspect_wav_bytes


def _make_wav_bytes(
    *,
    sample_rate: int = 16000,
    duration_sec: float = 0.6,
    freq_hz: float = 200.0,
    amplitude: float = 0.4,
) -> bytes:
    n_frames = max(1, int(round(sample_rate * duration_sec)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        raw = bytearray()
        max_val = int(32767 * amplitude)
        for idx in range(n_frames):
            val = int(max_val * math.sin(2.0 * math.pi * freq_hz * (idx / sample_rate)))
            raw.extend(struct.pack("<h", val))
        wf.writeframes(bytes(raw))
    return buf.getvalue()


def _voice_settings_for_tmp(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        voice_output_dir=tmp_path / "voice_outputs",
        voice_asr_backend="local_fallback",
        voice_tts_backend="local_fallback",
        voice_asr_colab_url=None,
        voice_tts_colab_url=None,
        **overrides,
    )


@pytest.fixture()
def voice_client(tmp_path: Path):
    cfg = _voice_settings_for_tmp(tmp_path)
    app.dependency_overrides[get_voice_settings] = lambda: cfg
    try:
        with TestClient(app) as client:
            yield client, cfg
    finally:
        app.dependency_overrides.clear()


def _assert_ai_generated_wav_headers(headers) -> None:
    assert headers.get("x-mother-ai-generated") == "true"
    assert headers.get("x-mother-ai-label") == "AI-generated"
    assert headers.get("x-mother-ai-memory-type") == "generated"


def test_synthesize_json_and_audio_playback_roundtrip(voice_client):
    client, cfg = voice_client
    resp = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "காலை வணக்கம் அம்மா", "language": "ta"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ai_generated"] is True
    assert body["ai_generated_label"] == "AI-generated"
    assert body["memory_type"] == "generated"
    assert body["language"] == "ta"
    assert body["reference_used"] is False
    assert body["audio_format"] == "wav"
    assert body["synthesized_audio_url"] == f"/api/v1/voice/audio/{body['audio_id']}"

    decoded = base64.b64decode(body["audio_base64"])
    metrics = inspect_wav_bytes(decoded)
    assert metrics["duration_sec"] > 0.0
    assert metrics["rms_dbfs"] > -60.0

    # Playback URL serves matching WAV bytes with AI-generated headers
    audio_resp = client.get(body["synthesized_audio_url"])
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"].startswith("audio/wav")
    _assert_ai_generated_wav_headers(audio_resp.headers)
    assert audio_resp.content == decoded
    assert (cfg.voice_output_dir / f"{body['audio_id']}.wav").is_file()
    assert (cfg.voice_output_dir / f"{body['audio_id']}.json").is_file()


def test_synthesize_json_with_reference_path_keeps_source_untouched(
    voice_client, tmp_path: Path
):
    client, _ = voice_client
    ref_path = tmp_path / "mother_ref.wav"
    ref_path.write_bytes(_make_wav_bytes(freq_hz=235.0, duration_sec=0.7))
    before_hash = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    before_mtime = ref_path.stat().st_mtime_ns

    resp = client.post(
        "/api/v1/voice/synthesize",
        json={
            "text": "Did you eat breakfast today?",
            "language": "auto",
            "reference_audio_path": str(ref_path),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reference_used"] is True
    assert body["language"] == "en"
    assert body["ai_generated"] is True
    assert hashlib.sha256(ref_path.read_bytes()).hexdigest() == before_hash
    assert ref_path.stat().st_mtime_ns == before_mtime


def test_synthesize_multipart_upload_precedence_urlencoded_and_wav_format(
    voice_client, tmp_path: Path
):
    client, _ = voice_client

    # 1. Multipart uploaded reference_audio takes precedence over reference_audio_path
    path_ref = tmp_path / "low_ref.wav"
    path_ref.write_bytes(_make_wav_bytes(freq_hz=110.0, duration_sec=0.6))
    uploaded_ref = _make_wav_bytes(freq_hz=280.0, duration_sec=0.6)

    mp_resp = client.post(
        "/api/v1/voice/synthesize",
        data={
            "text": "Morning coffee ready-ஆ?",
            "language": "ta-en",
            "reference_audio_path": str(tmp_ref := tmp_path / "nonexistent_ignored.wav"),
        },
        files={"reference_audio": ("uploaded_ref.wav", uploaded_ref, "audio/wav")},
    )
    assert not tmp_ref.exists()
    assert mp_resp.status_code == 200
    mp_body = mp_resp.json()
    assert mp_body["reference_used"] is True
    assert mp_body["ai_generated"] is True
    mp_pitch = inspect_wav_bytes(base64.b64decode(mp_body["audio_base64"]))["estimated_pitch_hz"]

    # Compare against using the low-pitch path_ref alone to confirm upload took precedence
    path_only_resp = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "Morning coffee ready-ஆ?", "language": "ta-en", "reference_audio_path": str(path_ref)},
    )
    assert path_only_resp.status_code == 200
    path_pitch = inspect_wav_bytes(
        base64.b64decode(path_only_resp.json()["audio_base64"])
    )["estimated_pitch_hz"]
    assert mp_pitch > path_pitch

    # 2. application/x-www-form-urlencoded
    form_resp = client.post(
        "/api/v1/voice/synthesize",
        data={"text": "Take care amma", "language": "en"},
    )
    assert form_resp.status_code == 200
    assert form_resp.json()["ai_generated"] is True

    # 3. response_format="wav" returns raw WAV bytes + AI-generated headers
    wav_resp = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "வணக்கம்", "language": "ta", "response_format": "wav"},
    )
    assert wav_resp.status_code == 200
    assert wav_resp.headers["content-type"].startswith("audio/wav")
    _assert_ai_generated_wav_headers(wav_resp.headers)
    assert inspect_wav_bytes(wav_resp.content)["duration_sec"] > 0.0


def test_get_synthesized_audio_unknown_and_traversal(voice_client):
    client, _ = voice_client

    not_found = client.get("/api/v1/voice/audio/voice_nonexistent_123")
    assert not_found.status_code == 404

    for bad_id in ("bad.id", "..%2Fsecret", "voice..wav"):
        resp = client.get(f"/api/v1/voice/audio/{bad_id}")
        assert resp.status_code in {400, 404}


def test_chat_voice_end_to_end_without_and_with_reference(voice_client, tmp_path: Path):
    client, _ = voice_client
    query_wav = _make_wav_bytes(duration_sec=0.7, freq_hz=185.0)

    # 1. Without reference clip
    resp = client.post(
        "/api/v1/chat/voice",
        files={"audio": ("user_query.wav", query_wav, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"].strip()
    assert body["detected_language"] in {"ta", "en", "ta-en"}
    assert body["asr_backend"] == "local_fallback"
    assert body["responder_mode"] == "phase3_placeholder"
    assert body["sources"] == []
    assert body["ai_text"].strip()
    assert body["reference_used"] is False
    assert body["ai_generated"] is True
    assert body["ai_generated_label"] == "AI-generated"
    assert body["memory_type"] == "generated"

    wav_metrics = inspect_wav_bytes(base64.b64decode(body["audio_base64"]))
    assert wav_metrics["duration_sec"] > 0.0

    audio_resp = client.get(body["synthesized_audio_url"])
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"].startswith("audio/wav")
    _assert_ai_generated_wav_headers(audio_resp.headers)

    # 2. With reference clip and explicit local_fallback backends
    ref_wav = _make_wav_bytes(duration_sec=0.6, freq_hz=230.0)
    resp_ref = client.post(
        "/api/v1/chat/voice",
        data={
            "language": "ta",
            "asr_backend": "local_fallback",
            "tts_backend": "local_fallback",
        },
        files={
            "audio": ("query.wav", query_wav, "audio/wav"),
            "reference_audio": ("ref.wav", ref_wav, "audio/wav"),
        },
    )
    assert resp_ref.status_code == 200
    body_ref = resp_ref.json()
    assert body_ref["detected_language"] == "ta"
    assert body_ref["reference_used"] is True
    assert body_ref["tts_backend"] == "local_fallback"
    assert body_ref["ai_generated"] is True


def test_voice_api_deterministic_400_415_422_503_errors(voice_client, tmp_path: Path):
    client, _ = voice_client
    valid_wav = _make_wav_bytes(duration_sec=0.5)

    # --- 400 Bad Request ---
    # Missing reference_audio_path
    r_missing = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "Hello", "reference_audio_path": str(tmp_path / "missing.wav")},
    )
    assert r_missing.status_code == 400

    # Directory passed as reference_audio_path
    r_dir = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "Hello", "reference_audio_path": str(tmp_path)},
    )
    assert r_dir.status_code == 400

    # Unknown backend ("xtts")
    r_bad_tts = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "Hello", "backend": "xtts"},
    )
    assert r_bad_tts.status_code == 400

    r_bad_chat_asr = client.post(
        "/api/v1/chat/voice",
        data={"asr_backend": "xtts"},
        files={"audio": ("q.wav", valid_wav, "audio/wav")},
    )
    assert r_bad_chat_asr.status_code == 400

    # --- 415 Unsupported Media Type ---
    r_ct = client.post(
        "/api/v1/voice/synthesize",
        content=b"text=hello",
        headers={"Content-Type": "text/plain"},
    )
    assert r_ct.status_code == 415

    r_corrupt_wav = client.post(
        "/api/v1/chat/voice",
        files={"audio": ("bad.wav", b"RIFF\x10\x00\x00\x00WAVEcorrupt", "audio/wav")},
    )
    assert r_corrupt_wav.status_code == 415

    r_bad_ext = client.post(
        "/api/v1/chat/voice",
        files={"audio": ("note.txt", b"not audio", "text/plain")},
    )
    assert r_bad_ext.status_code == 415

    # --- 422 Unprocessable Entity ---
    r_blank = client.post("/api/v1/voice/synthesize", json={"text": "   "})
    assert r_blank.status_code == 422

    r_bad_json = client.post(
        "/api/v1/voice/synthesize",
        content=b"{broken json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code == 422

    r_zero_chat = client.post(
        "/api/v1/chat/voice",
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )
    assert r_zero_chat.status_code == 422

    r_zero_ref = client.post(
        "/api/v1/voice/synthesize",
        data={"text": "Hello"},
        files={"reference_audio": ("empty.wav", b"", "audio/wav")},
    )
    assert r_zero_ref.status_code == 422

    # --- 503 Service Unavailable ---
    r_503_tts = client.post(
        "/api/v1/voice/synthesize",
        json={"text": "Hello", "backend": "indicf5"},
    )
    assert r_503_tts.status_code == 503

    r_503_asr = client.post(
        "/api/v1/chat/voice",
        data={"asr_backend": "colab_http"},
        files={"audio": ("q.wav", valid_wav, "audio/wav")},
    )
    assert r_503_asr.status_code == 503


def test_voice_api_rejects_unsafe_data_raw_output_dir():
    unsafe_cfg = Settings(
        voice_output_dir=Path("./data/raw/should_not_write"),
        voice_asr_backend="local_fallback",
        voice_tts_backend="local_fallback",
    )
    app.dependency_overrides[get_voice_settings] = lambda: unsafe_cfg
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/voice/synthesize", json={"text": "Hello"})
            assert resp.status_code == 400
    finally:
        app.dependency_overrides.clear()
    assert not Path("./data/raw/should_not_write").exists()


def test_voice_api_413_bounded_upload_and_reference_file_limits(tmp_path: Path):
    small_limit_cfg = _voice_settings_for_tmp(tmp_path, voice_max_upload_bytes=1024)
    oversized_wav = _make_wav_bytes(duration_sec=0.5)  # ~16 KB > 1024 bytes
    oversized_ref = tmp_path / "big_ref.wav"
    oversized_ref.write_bytes(oversized_wav)

    app.dependency_overrides[get_voice_settings] = lambda: small_limit_cfg
    try:
        with TestClient(app) as client:
            # Oversized UploadFile on /voice/synthesize
            r_up_syn = client.post(
                "/api/v1/voice/synthesize",
                data={"text": "Hello"},
                files={"reference_audio": ("big.wav", oversized_wav, "audio/wav")},
            )
            assert r_up_syn.status_code == 413

            # Oversized local file via reference_audio_path on /voice/synthesize
            r_path_syn = client.post(
                "/api/v1/voice/synthesize",
                json={"text": "Hello", "reference_audio_path": str(oversized_ref)},
            )
            assert r_path_syn.status_code == 413

            # Oversized UploadFile on /chat/voice
            r_up_chat = client.post(
                "/api/v1/chat/voice",
                files={"audio": ("big.wav", oversized_wav, "audio/wav")},
            )
            assert r_up_chat.status_code == 413
    finally:
        app.dependency_overrides.clear()
