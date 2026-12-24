"""Black-box and unit tests for Phase 4 voice engine, CLI, evaluator, and notebook."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import wave

import httpx
import pytest

from app.core.config import Settings
from app.voice.asr import (
    ColabHTTPASRBackend,
    LocalFallbackASRBackend,
    create_asr_backend,
)
from app.voice.audio_utils import (
    AudioFormatError,
    AudioValidationError,
    VoiceBackendUnavailableError,
    assert_safe_output_path,
    inspect_wav_bytes,
    normalize_audio_to_wav_bytes,
    synthesize_local_speech_wav,
)
from app.voice.chat_responder import PlaceholderPhase3Responder
from app.voice.tts import (
    ColabHTTPTTSBackend,
    LocalFallbackTTSBackend,
    create_tts_backend,
    save_synthesized_audio,
)
from app.voice.voice_evaluator import (
    BENCHMARK_SENTENCES,
    EVALUATION_DIMENSIONS,
    evaluate_tts_benchmark,
    measure_mother_voice_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"


def _make_pcm_wav(
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
    duration_sec: float = 0.6,
    freq_hz: float = 200.0,
    amplitude: float = 0.4,
) -> bytes:
    """Create a synthetic PCM RIFF/WAVE payload in memory."""
    n_frames = max(1, int(round(sample_rate * duration_sec)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        if sample_width == 2:
            raw = bytearray()
            max_val = int(32767 * amplitude)
            for idx in range(n_frames):
                val = int(max_val * math.sin(2.0 * math.pi * freq_hz * (idx / sample_rate)))
                frame = struct.pack("<h", val)
                raw.extend(frame * channels)
            wf.writeframes(bytes(raw))
        elif sample_width == 3:
            # 24-bit PCM samples for testing non-16-bit WAV fallback routing
            raw = bytearray()
            max_val = int(8388607 * amplitude)
            for idx in range(n_frames):
                val = int(max_val * math.sin(2.0 * math.pi * freq_hz * (idx / sample_rate)))
                sample_bytes = val.to_bytes(3, byteorder="little", signed=True)
                raw.extend(sample_bytes * channels)
            wf.writeframes(bytes(raw))
        else:
            raise ValueError(f"Unsupported synthetic sample_width: {sample_width}")
    return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthesize_local_speech_wav_and_pitch_conditioning(tmp_path: Path):
    wav_en = synthesize_local_speech_wav("Good morning, did you eat breakfast?", "en")
    assert wav_en[:4] == b"RIFF"
    assert wav_en[8:12] == b"WAVE"

    metrics = inspect_wav_bytes(wav_en)
    assert metrics["sample_rate"] == 16000
    assert metrics["channels"] == 1
    assert metrics["sample_width"] == 2
    assert metrics["duration_sec"] >= 0.6
    assert metrics["rms_dbfs"] > -40.0
    assert metrics["clipping_ratio"] < 0.05

    # Longer text yields longer duration
    wav_long = synthesize_local_speech_wav(
        "Good morning, please have your breakfast and remember to drink plenty of water today.",
        "en",
    )
    assert inspect_wav_bytes(wav_long)["duration_sec"] > metrics["duration_sec"]

    # Reference file conditioning leaves original reference file completely untouched
    low_ref = tmp_path / "ref_low.wav"
    high_ref = tmp_path / "ref_high.wav"
    low_ref.write_bytes(_make_pcm_wav(freq_hz=120.0, duration_sec=0.8))
    high_ref.write_bytes(_make_pcm_wav(freq_hz=265.0, duration_sec=0.8))

    low_hash, low_mtime = _sha256(low_ref), low_ref.stat().st_mtime_ns
    high_hash, high_mtime = _sha256(high_ref), high_ref.stat().st_mtime_ns

    backend = LocalFallbackTTSBackend()
    res_low = backend.synthesize("Take care today.", language="en", reference_audio_path=low_ref)
    res_high = backend.synthesize("Take care today.", language="en", reference_audio_path=high_ref)

    assert res_low.reference_used is True
    assert res_high.reference_used is True
    assert inspect_wav_bytes(res_low.audio_bytes)["estimated_pitch_hz"] < inspect_wav_bytes(
        res_high.audio_bytes
    )["estimated_pitch_hz"]

    assert _sha256(low_ref) == low_hash
    assert low_ref.stat().st_mtime_ns == low_mtime
    assert _sha256(high_ref) == high_hash
    assert high_ref.stat().st_mtime_ns == high_mtime


def test_normalize_audio_to_wav_bytes_and_ffmpeg_fallback(monkeypatch: pytest.MonkeyPatch):
    # 1. Valid 16-bit mono 16kHz passes through cleanly
    mono_16k = _make_pcm_wav(sample_rate=16000, channels=1, sample_width=2, duration_sec=0.5)
    assert normalize_audio_to_wav_bytes(mono_16k, filename="sample.wav") == mono_16k

    # 2. Valid 16-bit stereo 44.1kHz downmixes & resamples to 16kHz mono pure-stdlib
    stereo_44k = _make_pcm_wav(sample_rate=44100, channels=2, sample_width=2, duration_sec=0.5)
    normalized = normalize_audio_to_wav_bytes(stereo_44k, filename="stereo.wav", sample_rate=16000)
    norm_metrics = inspect_wav_bytes(normalized)
    assert norm_metrics["sample_rate"] == 16000
    assert norm_metrics["channels"] == 1
    assert norm_metrics["sample_width"] == 2
    assert 0.45 <= norm_metrics["duration_sec"] <= 0.55

    # 3. Non-16-bit WAV (24-bit, sampwidth=3) routes through ffmpeg fallback
    wav_24bit = _make_pcm_wav(sample_rate=16000, channels=1, sample_width=3, duration_sec=0.4)
    ffmpeg_calls: list[list[str]] = []

    def _fake_ffmpeg_success(cmd, capture_output=True, text=True, check=False):
        ffmpeg_calls.append(list(cmd))
        dst = Path(cmd[-1])
        dst.write_bytes(mono_16k)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("app.voice.audio_utils.subprocess.run", _fake_ffmpeg_success)
    converted = normalize_audio_to_wav_bytes(wav_24bit, filename="hi_res.wav", sample_rate=16000)
    assert len(ffmpeg_calls) == 1
    assert ffmpeg_calls[0][0] == "ffmpeg"
    assert inspect_wav_bytes(converted)["sample_width"] == 2

    # 4. Corrupt WAV & empty/unsupported audio error mappings
    with pytest.raises(AudioValidationError):
        normalize_audio_to_wav_bytes(b"")

    with pytest.raises(AudioFormatError):
        normalize_audio_to_wav_bytes(b"hello", filename="notes.txt")

    with pytest.raises(AudioFormatError):
        normalize_audio_to_wav_bytes(b"not-a-riff-header", filename="fake.wav")

    # Truncated RIFF/WAVE triggers wave.Error/EOFError/struct.error -> AudioFormatError
    corrupt_riff = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00"
    with pytest.raises(AudioFormatError):
        normalize_audio_to_wav_bytes(corrupt_riff, filename="corrupt.wav")


@pytest.mark.parametrize(
    "unsafe_target",
    [
        Path("data/raw/output.wav"),
        Path("./data/raw/audio/sample.wav"),
        Path("data/raw/text/report.json"),
    ],
)
def test_assert_safe_output_path_rejects_data_raw(unsafe_target: Path, tmp_path: Path):
    with pytest.raises(AudioValidationError):
        assert_safe_output_path(unsafe_target)

    # Also verify save_synthesized_audio refuses data/raw without creating directories/files
    result = LocalFallbackTTSBackend().synthesize("Safe text", language="en")
    with pytest.raises(AudioValidationError):
        save_synthesized_audio(
            result,
            tmp_path,
            source_text="Safe text",
            output_wav_path=unsafe_target,
        )

    assert assert_safe_output_path(tmp_path / "safe.wav") == (tmp_path / "safe.wav").resolve()


@pytest.mark.parametrize("lang_hint", ["ta", "en", "ta-en", "auto"])
def test_local_fallback_asr_backend_multilingual_and_errors(lang_hint: str):
    asr = LocalFallbackASRBackend()
    wav_in = _make_pcm_wav(duration_sec=0.7)
    res = asr.transcribe(wav_in, filename="clip.wav", language_hint=lang_hint)
    assert res.text.strip()
    expected_lang = "ta-en" if lang_hint == "auto" else lang_hint
    assert res.language == expected_lang
    assert res.backend == "local_fallback"
    assert res.confidence == pytest.approx(0.65)
    assert res.duration_sec > 0.0
    assert len(res.segments) == 1

    with pytest.raises(AudioValidationError):
        asr.transcribe(b"", filename="empty.wav")

    with pytest.raises(AudioFormatError):
        asr.transcribe(b"RIFF\x10\x00\x00\x00WAVEbroken", filename="broken.wav")


@pytest.mark.parametrize(
    ("text", "lang", "expected_lang"),
    [
        ("காலை வணக்கம் அம்மா", "ta", "ta"),
        ("Good morning amma", "en", "en"),
        ("Morning coffee குடிச்சாச்சா?", "ta-en", "ta-en"),
        ("சாப்பிட்டாயா?", "auto", "ta"),
        ("How are you today?", "auto", "en"),
        ("இன்னைக்கு office போறியா?", "auto", "ta-en"),
    ],
)
def test_local_fallback_tts_backend_languages_and_validation(
    text: str, lang: str, expected_lang: str
):
    tts = LocalFallbackTTSBackend()
    res = tts.synthesize(text, language=lang)
    assert res.language == expected_lang
    assert res.backend == "local_fallback"
    assert res.ai_generated is True
    assert res.ai_generated_label == "AI-generated"
    assert res.memory_type == "generated"
    assert inspect_wav_bytes(res.audio_bytes)["rms_dbfs"] > -60.0

    for blank in ("", "   \n\t "):
        with pytest.raises(AudioValidationError):
            tts.synthesize(blank, language="en")


def test_backend_factories_validation_and_unavailability(monkeypatch: pytest.MonkeyPatch):
    cfg = Settings()

    # Unknown backends (including excluded XTTS) raise AudioValidationError
    for bad_name in ("xtts", "xtts-v2", "unknown_engine"):
        with pytest.raises(AudioValidationError):
            create_asr_backend(cfg, override=bad_name)
        with pytest.raises(AudioValidationError):
            create_tts_backend(cfg, override=bad_name)

    # Explicit remote/optional backends without configuration/library raise VoiceBackendUnavailableError
    with pytest.raises(VoiceBackendUnavailableError):
        create_asr_backend(cfg, override="colab_http")

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(VoiceBackendUnavailableError):
        create_asr_backend(cfg, override="faster_whisper")

    for tts_name in ("colab_http", "indicf5", "indic_speak"):
        with pytest.raises(VoiceBackendUnavailableError):
            create_tts_backend(cfg, override=tts_name)


def test_colab_http_wire_contracts_via_mock_transport(monkeypatch: pytest.MonkeyPatch):
    captured_requests: list[tuple[str, str, bytes]] = []
    remote_wav = _make_pcm_wav(duration_sec=0.5, freq_hz=210.0)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        captured_requests.append(
            (str(request.url), request.headers.get("content-type", ""), body)
        )
        if request.url.path == "/asr":
            return httpx.Response(
                200,
                json={
                    "text": "இன்னைக்கு office போறியா?",
                    "language": "ta-en",
                    "confidence": 0.94,
                    "segments": [{"start": 0.0, "end": 0.5, "text": "இன்னைக்கு office போறியா?"}],
                },
            )
        if request.url.path == "/tts-wav":
            return httpx.Response(200, content=remote_wav, headers={"content-type": "audio/wav"})
        if request.url.path == "/tts-json":
            return httpx.Response(
                200,
                json={
                    "audio_base64": base64.b64encode(remote_wav).decode("ascii"),
                    "sample_rate": 16000,
                    "model_name": "indic_speak_v1",
                },
            )
        return httpx.Response(503, text="backend error")

    transport = httpx.MockTransport(_handler)

    def _mock_post(url, **kwargs):
        with httpx.Client(transport=transport) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr(httpx, "post", _mock_post)

    # 1. ASR multipart wire contract: files={"file": ...}, data={"language_hint": ...}
    asr_client = ColabHTTPASRBackend("https://colab.example.test/asr")
    asr_res = asr_client.transcribe(_make_pcm_wav(), filename="query.wav", language_hint="ta-en")
    assert asr_res.backend == "colab_http"
    assert asr_res.language == "ta-en"
    assert asr_res.confidence == pytest.approx(0.94)
    assert asr_res.text == "இன்னைக்கு office போறியா?"

    asr_url, asr_ct, asr_body = captured_requests[0]
    assert asr_url == "https://colab.example.test/asr"
    assert "multipart/form-data" in asr_ct
    assert b'name="file"; filename="query.wav"' in asr_body
    assert b'name="language_hint"' in asr_body
    assert b"ta-en" in asr_body

    # 2. TTS multipart wire contract (raw audio/wav response + reference_audio upload)
    tts_wav_client = ColabHTTPTTSBackend("https://colab.example.test/tts-wav", model_name="indicf5")
    tts_res1 = tts_wav_client.synthesize(
        "Hello amma",
        language="en",
        reference_audio_bytes=_make_pcm_wav(duration_sec=0.4),
        reference_filename="mother_clip.wav",
    )
    assert tts_res1.backend == "colab_http"
    assert tts_res1.model_name == "indicf5"
    assert tts_res1.reference_used is True
    assert tts_res1.ai_generated is True

    tts_url, tts_ct, tts_body = captured_requests[1]
    assert tts_url == "https://colab.example.test/tts-wav"
    assert "multipart/form-data" in tts_ct
    assert b'name="text"' in tts_body
    assert b'name="language"' in tts_body
    assert b'name="model"' in tts_body
    assert b"indicf5" in tts_body
    assert b'name="reference_audio"; filename="mother_clip.wav"' in tts_body

    # 3. TTS JSON audio_base64 response without reference_audio
    tts_json_client = ColabHTTPTTSBackend("https://colab.example.test/tts-json", model_name="indic_speak")
    tts_res2 = tts_json_client.synthesize("வணக்கம்", language="ta")
    assert tts_res2.model_name == "indic_speak_v1"
    assert tts_res2.reference_used is False
    assert b'name="reference_audio"' not in captured_requests[2][2]

    # 4. Non-200 remote response maps to VoiceBackendUnavailableError
    failing_tts = ColabHTTPTTSBackend("https://colab.example.test/fail")
    with pytest.raises(VoiceBackendUnavailableError):
        failing_tts.synthesize("Hello", language="en")


def test_tts_cli_entrypoint_writes_wav_and_sidecar_and_blocks_raw(tmp_path: Path):
    ref_wav = tmp_path / "ref_mother.wav"
    ref_wav.write_bytes(_make_pcm_wav(freq_hz=215.0, duration_sec=0.7))
    ref_hash = _sha256(ref_wav)
    ref_mtime = ref_wav.stat().st_mtime_ns

    out_wav = tmp_path / "outputs" / "cli_reply.wav"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.voice.tts",
            "--text",
            "சாப்பிட்டாயா அம்மா?",
            "--ref",
            str(ref_wav),
            "--language",
            "ta",
            "--out",
            str(out_wav),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stdout_summary = json.loads(proc.stdout)
    assert stdout_summary["ai_generated"] is True
    assert stdout_summary["ai_generated_label"] == "AI-generated"
    assert stdout_summary["memory_type"] == "generated"
    assert stdout_summary["reference_used"] is True

    assert out_wav.is_file()
    metrics = inspect_wav_bytes(out_wav.read_bytes())
    assert metrics["duration_sec"] > 0.0
    assert metrics["rms_dbfs"] > -60.0

    sidecar_path = out_wav.with_suffix(".json")
    assert sidecar_path.is_file()
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["ai_generated"] is True
    assert sidecar["ai_generated_label"] == "AI-generated"
    assert sidecar["memory_type"] == "generated"
    assert sidecar["language"] == "ta"
    assert sidecar["reference_used"] is True

    # Reference clip untouched
    assert _sha256(ref_wav) == ref_hash
    assert ref_wav.stat().st_mtime_ns == ref_mtime

    # Writing inside data/raw/ must be rejected with non-zero exit
    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.voice.tts",
            "--text",
            "Blocked write",
            "--out",
            "data/raw/should_never_exist.wav",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert not (REPO_ROOT / "data" / "raw" / "should_never_exist.wav").exists()


def test_benchmark_sentences_dataset_measurement_and_evaluator(tmp_path: Path):
    # 1. Exact 36 benchmark sentences: 12 ta, 12 en, 12 ta-en across everyday/question/long
    assert len(BENCHMARK_SENTENCES) == 36
    for lang in ("ta", "en", "ta-en"):
        lang_items = [s for s in BENCHMARK_SENTENCES if s.language == lang]
        assert len(lang_items) == 12
        assert {s.category for s in lang_items} == {"everyday", "question", "long"}

    assert set(EVALUATION_DIMENSIONS) == {
        "pronunciation_accuracy",
        "voice_similarity",
        "naturalness",
        "rhythm",
        "code_switching",
        "audio_artifacts",
    }

    # 2. measure_mother_voice_dataset filtering & compatibility when `verified` is omitted
    rows = [
        {"speaker": "mother", "verified": True, "overlapping": False, "duration_sec": 60.0, "language": "ta"},
        {"speaker": "mother", "overlapping": False, "start": 0.0, "end": 30.0, "language": "en"},  # omitted verified -> included
        {"speaker": "son", "verified": True, "overlapping": False, "duration_sec": 45.0, "language": "ta"},
        {"speaker": "mother", "verified": False, "overlapping": False, "duration_sec": 20.0, "language": "ta"},
        {"speaker": "mother", "verified": True, "overlapping": True, "duration_sec": 15.0, "language": "ta"},
        {"speaker": "mother", "verified": True, "overlapping": False, "noisy": True, "duration_sec": 10.0},
        {"speaker": "mother", "verified": True, "overlapping": False, "clipped": True, "duration_sec": 10.0},
        {"speaker": "mother", "verified": True, "overlapping": False, "usable": False, "duration_sec": 10.0},
    ]
    jsonl_path = tmp_path / "voice_dataset.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds_metrics = measure_mother_voice_dataset(jsonl_path=jsonl_path)
    assert ds_metrics["total_segments"] == 8
    assert ds_metrics["mother_clean_segments"] == 2
    assert ds_metrics["mother_clean_seconds"] == pytest.approx(90.0)
    assert ds_metrics["mother_clean_minutes"] == pytest.approx(1.5)
    assert ds_metrics["usable_ratio"] == pytest.approx(0.25)
    assert ds_metrics["languages"] == {"ta": 1, "en": 1}

    # 3. evaluate_tts_benchmark with pending and scored rubrics
    tts = LocalFallbackTTSBackend()
    ref_bytes = _make_pcm_wav(duration_sec=0.5, freq_hz=200.0)
    sample_ratings = {
        "ta_01": {
            "pronunciation_accuracy": 4.5,
            "voice_similarity": 4.0,
            "naturalness": 4.0,
            "rhythm": 4.2,
            "code_switching": 4.0,
            "audio_artifacts": 4.8,
        }
    }
    report = evaluate_tts_benchmark(
        tts,
        reference_audio_bytes=ref_bytes,
        ratings=sample_ratings,
        output_audio_dir=tmp_path / "bench_wavs",
    )
    assert report["ai_generated"] is True
    assert report["ai_generated_label"] == "AI-generated"
    assert report["memory_type"] == "generated"
    assert report["total_sentences"] == 36
    assert report["passed_sentences"] == 36
    assert report["pass_rate"] == pytest.approx(1.0)
    assert set(report["by_language"]) == {"ta", "en", "ta-en"}
    assert report["rubric_summary"]["status"] == "scored"
    assert report["rubric_summary"]["rated_sentences"] == 1

    # 4. CLI synthetic mode
    report_out = tmp_path / "eval_report.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.voice.voice_evaluator",
            "--synthetic",
            "--report-out",
            str(report_out),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert report_out.is_file()
    saved_report = json.loads(report_out.read_text(encoding="utf-8"))
    assert saved_report["synthetic_mode"] is True
    assert saved_report["ai_generated"] is True
    assert saved_report["benchmark"]["total_sentences"] == 36
    assert saved_report["dataset_metrics"]["mother_clean_segments"] == 3


def test_placeholder_phase3_responder_multilingual():
    responder = PlaceholderPhase3Responder()
    for lang in ("ta", "en", "ta-en", "unknown"):
        reply = responder.respond("Test message", lang)
        assert reply.reply_text.strip()
        assert reply.sources == []
        assert reply.responder_mode == "phase3_placeholder"
        assert reply.ai_generated is True
        assert reply.ai_generated_label == "AI-generated"
        assert reply.memory_type == "generated"


def test_phase4_colab_kaggle_notebook_structure_and_requirements():
    nb_path = REPO_ROOT / "notebooks" / "03_tts_voice_evaluation.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    full_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
    )
    assert "RUNTIME = 'auto'" in full_source
    assert "colab" in full_source.lower() and "kaggle" in full_source.lower()
    assert "USE_SYNTHETIC_FIXTURES" in full_source
    assert "xtts" in full_source.lower()
    assert "IndicF5" in full_source and "Indic-Speak" in full_source
    assert "'ta'" in full_source and "'en'" in full_source and "'ta-en'" in full_source
    for dim in EVALUATION_DIMENSIONS:
        assert dim in full_source
    assert "/synthesize" in full_source
    assert "ai_generated" in full_source
    assert "AI-generated" in full_source
