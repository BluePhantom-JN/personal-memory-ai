"""Unit tests for the optional standalone local IndicF5 HTTP server."""

from __future__ import annotations

import importlib.util
import io
import math
from pathlib import Path
import struct
import sys
import wave

from fastapi.testclient import TestClient
import httpx
import pytest

from app.voice.tts import ColabHTTPTTSBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = REPO_ROOT / "tools" / "indicf5_local" / "server.py"


def _load_server_module():
    spec = importlib.util.spec_from_file_location("indicf5_local_server", SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_wav(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    n_frames = max(1, int(round(sample_rate * duration_sec)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        raw = bytearray()
        for idx in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * 220.0 * (idx / sample_rate)))
            raw.extend(struct.pack("<h", val))
        wf.writeframes(bytes(raw))
    return buf.getvalue()


class _FakeEngine:
    def __init__(self, module, *, error: Exception | None = None, device: str = "cpu") -> None:
        self.module = module
        self.error = error
        self.device = device
        self.model_id = "ai4bharat/IndicF5"
        self.sample_rate = 24000
        self.is_loaded = True
        self.calls: list[dict] = []

    def load(self) -> None:
        self.is_loaded = True

    def synthesize(
        self,
        text: str,
        ref_wav_bytes: bytes,
        ref_text: str,
        *,
        language: str = "auto",
    ) -> bytes:
        self.calls.append(
            {
                "text": text,
                "ref_len": len(ref_wav_bytes),
                "ref_text": ref_text,
                "language": language,
            }
        )
        if self.error is not None:
            raise self.error
        return _make_wav(duration_sec=0.2, sample_rate=self.sample_rate)


def test_health_and_loopback_validation():
    mod = _load_server_module()
    assert mod.validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert mod.validate_loopback_host("localhost") == "localhost"
    assert mod.validate_loopback_host("::1") == "::1"
    with pytest.raises(ValueError, match="non-loopback"):
        mod.validate_loopback_host("0.0.0.0")
    with pytest.raises(ValueError, match="non-loopback"):
        mod.validate_loopback_host("192.168.1.5")

    assert mod.resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="Unsupported device"):
        mod.resolve_device("tpu")

    engine = _FakeEngine(mod)
    client = TestClient(mod.create_app(engine))
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "indicf5_local"
    assert body["device"] == "cpu"
    assert body["loaded"] is True
    assert body["candidates"] == ["indicf5"]
    assert body["default_reference_configured"] is False


def test_synthesize_with_uploaded_clip_and_headers():
    mod = _load_server_module()
    engine = _FakeEngine(mod)
    client = TestClient(mod.create_app(engine))
    ref_wav = _make_wav()

    resp = client.post(
        "/synthesize",
        data={
            "text": "வணக்கம்",
            "language": "ta",
            "model": "indicf5",
            "reference_text": "காலை வணக்கம்",
        },
        files={"reference_audio": ("ref.wav", ref_wav, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.headers["X-Mother-AI-Generated"] == "true"
    assert resp.headers["X-Mother-AI-Label"] == "AI-generated"
    assert resp.headers["X-Mother-AI-Memory-Type"] == "generated"
    assert resp.headers["X-Mother-AI-Device"] == "cpu"
    assert resp.content[:4] == b"RIFF"
    assert engine.calls == [
        {
            "text": "வணக்கம்",
            "ref_len": len(ref_wav),
            "ref_text": "காலை வணக்கம்",
            "language": "ta",
        }
    ]


def test_synthesize_uses_default_ref_and_sidecar_txt(tmp_path: Path):
    mod = _load_server_module()
    ref_path = tmp_path / "synthetic_ref.wav"
    ref_path.write_bytes(_make_wav())
    ref_path.with_suffix(".txt").write_text("Synthetic transcript", encoding="utf-8")

    engine = _FakeEngine(mod)
    client = TestClient(mod.create_app(engine, default_ref_audio=ref_path))
    assert client.get("/health").json()["default_reference_configured"] is True

    resp = client.post("/synthesize", data={"text": "Hello", "language": "en"})
    assert resp.status_code == 200
    assert engine.calls[0]["ref_text"] == "Synthetic transcript"


def test_synthesize_validation_and_error_statuses(tmp_path: Path):
    mod = _load_server_module()
    ref_wav = _make_wav()

    # Excluded model rejected
    client = TestClient(mod.create_app(_FakeEngine(mod), max_upload_bytes=512))
    assert (
        client.post(
            "/synthesize",
            data={"text": "Hi", "model": "xtts", "reference_text": "Hi"},
            files={"reference_audio": ("ref.wav", ref_wav, "audio/wav")},
        ).status_code
        == 400
    )

    # Empty text rejected
    assert client.post("/synthesize", data={"text": "   "}).status_code == 400

    # Missing reference clip rejected
    assert (
        client.post("/synthesize", data={"text": "Hi", "reference_text": "Hi"}).status_code == 400
    )

    # Missing reference text rejected when clip uploaded
    assert (
        client.post(
            "/synthesize",
            data={"text": "Hi"},
            files={"reference_audio": ("ref.wav", ref_wav[:100], "audio/wav")},
        ).status_code
        == 400
    )

    # Oversized upload rejected
    assert (
        client.post(
            "/synthesize",
            data={"text": "Hi", "reference_text": "Hi"},
            files={"reference_audio": ("ref.wav", ref_wav, "audio/wav")},
        ).status_code
        == 413
    )

    # Load failure -> 503 (never silent tone fallback)
    client_503 = TestClient(
        mod.create_app(_FakeEngine(mod, error=mod.IndicF5LoadError("missing weights")))
    )
    assert (
        client_503.post(
            "/synthesize",
            data={"text": "Hi", "reference_text": "Hi"},
            files={"reference_audio": ("ref.wav", ref_wav, "audio/wav")},
        ).status_code
        == 503
    )

    # Silent/no-audio failure -> 502
    client_502 = TestClient(
        mod.create_app(_FakeEngine(mod, error=mod.IndicF5NoAudioError("silent")))
    )
    assert (
        client_502.post(
            "/synthesize",
            data={"text": "Hi", "reference_text": "Hi"},
            files={"reference_audio": ("ref.wav", ref_wav, "audio/wav")},
        ).status_code
        == 502
    )


def test_engine_retries_silent_audio_and_never_returns_tones(tmp_path: Path):
    mod = _load_server_module()
    engine = mod.IndicF5LocalEngine(attempts=3, device="cpu", sample_rate=24000)

    calls = 0

    def _silent_then_good(text, ref_audio_path, ref_text):
        nonlocal calls
        calls += 1
        assert Path(ref_audio_path).is_file()
        assert ref_text == "Ref words"
        if calls < 2:
            return [0.0] * 100
        return [0.25 * math.sin(2.0 * math.pi * 220.0 * (i / 24000)) for i in range(4800)]

    engine._model = _silent_then_good
    wav_bytes = engine.synthesize("Test", _make_wav(), "Ref words")
    assert calls == 2
    assert wav_bytes[:4] == b"RIFF"

    # All attempts silent -> raises IndicF5NoAudioError
    engine_silent = mod.IndicF5LocalEngine(attempts=2, device="cpu", sample_rate=24000)
    engine_silent._model = lambda *args, **kwargs: [0.0] * 100
    with pytest.raises(mod.IndicF5NoAudioError):
        engine_silent.synthesize("Test", _make_wav(), "Ref words")


def test_colab_http_tts_backend_matches_local_server_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mod = _load_server_module()
    engine = _FakeEngine(mod)
    client = TestClient(mod.create_app(engine))

    ref_path = tmp_path / "ref.wav"
    ref_path.write_bytes(_make_wav())
    ref_path.with_suffix(".txt").write_text("Sidecar reference words", encoding="utf-8")

    def _fake_post(url: str, *, data=None, files=None, timeout=None):
        assert url == "http://127.0.0.1:8020/synthesize"
        return client.post("/synthesize", data=data, files=files)

    monkeypatch.setattr(httpx, "post", _fake_post)

    backend = ColabHTTPTTSBackend(
        endpoint_url="http://127.0.0.1:8020/synthesize",
        model_name="indicf5",
    )
    result = backend.synthesize(
        "Good morning",
        language="en",
        reference_audio_path=ref_path,
    )
    assert result.backend == "colab_http"
    assert result.model_name == "indicf5"
    assert result.reference_used is True
    assert result.ai_generated is True
    assert result.duration_sec > 0
    assert engine.calls[0]["ref_text"] == "Sidecar reference words"
