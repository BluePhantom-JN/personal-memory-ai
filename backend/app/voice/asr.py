"""Speech-to-text (ASR) backends for Tamil, English, and Tamil-English speech."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib.util
import io
import tempfile
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

from app.core.config import Settings
from app.ingestion.text_processor import detect_language
from app.voice.audio_utils import (
    AudioValidationError,
    VoiceBackendUnavailableError,
    inspect_wav_bytes,
    normalize_audio_to_wav_bytes,
)

ALLOWED_ASR_BACKENDS: frozenset[str] = frozenset(
    {"auto", "local_fallback", "faster_whisper", "colab_http"}
)

_LOCAL_TRANSCRIPTS: dict[str, str] = {
    "ta": "அம்மா, இன்று சாப்பிட்டீங்களா? உடம்பு நலமாக இருக்கா?",
    "en": "Hello amma, how are you feeling today?",
    "ta-en": "அம்மா, today evening phone பண்ணட்டுமா?",
}


@dataclass(slots=True)
class TranscriptionResult:
    """Normalized ASR output across local and remote backends."""

    text: str
    language: str
    confidence: float
    backend: str
    duration_sec: float
    segments: list[dict[str, Any]] = field(default_factory=list)


class BaseASRBackend(ABC):
    """Abstract speech-to-text backend interface."""

    @abstractmethod
    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe uploaded audio bytes into text with language metadata."""


class LocalFallbackASRBackend(BaseASRBackend):
    """CPU-only deterministic ASR fallback for code-first dev and offline tests."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        wav_bytes = normalize_audio_to_wav_bytes(
            audio_bytes, filename=filename, sample_rate=self.sample_rate
        )
        profile = inspect_wav_bytes(wav_bytes)

        hint = (language_hint or "auto").strip().lower()
        if hint in ("", "auto"):
            target_lang = "ta-en"
        elif hint in _LOCAL_TRANSCRIPTS:
            target_lang = hint
        else:
            raise AudioValidationError(
                f"Unsupported language hint {language_hint!r}; expected 'auto', 'ta', 'en', or 'ta-en'."
            )

        transcript = _LOCAL_TRANSCRIPTS[target_lang]
        detected = detect_language(transcript)
        final_lang = target_lang if detected == "unknown" else detected
        duration_sec = float(profile["duration_sec"])

        return TranscriptionResult(
            text=transcript,
            language=final_lang,
            confidence=0.65,
            backend="local_fallback",
            duration_sec=duration_sec,
            segments=[{"start": 0.0, "end": duration_sec, "text": transcript}],
        )


class FasterWhisperASRBackend(BaseASRBackend):
    """Lazy-imported faster-whisper ASR backend (CPU or GPU when installed)."""

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate: int = 16000,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.sample_rate = sample_rate
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise VoiceBackendUnavailableError(
                    "faster-whisper is not installed in this Python environment. "
                    "Use 'local_fallback' or configure VOICE_ASR_COLAB_URL for Colab GPU ASR."
                ) from exc
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        language_hint: str | None = None,
        show_progress: bool = False,
    ) -> TranscriptionResult:
        wav_bytes = normalize_audio_to_wav_bytes(
            audio_bytes, filename=filename, sample_rate=self.sample_rate
        )
        profile = inspect_wav_bytes(wav_bytes)
        model = self._get_model()

        hint = (language_hint or "").strip().lower()
        whisper_lang = hint if hint in {"ta", "en"} else None

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "input.wav"
            tmp_wav.write_bytes(wav_bytes)
            raw_segments, info = model.transcribe(str(tmp_wav), language=whisper_lang)
            segments_out: list[dict[str, Any]] = []
            texts: list[str] = []
            for seg in tqdm(
                raw_segments,
                desc="Whisper decoding",
                unit="seg",
                leave=False,
                dynamic_ncols=True,
                disable=not show_progress,
            ):
                seg_text = str(getattr(seg, "text", "")).strip()
                if seg_text:
                    texts.append(seg_text)
                segments_out.append(
                    {
                        "start": round(float(getattr(seg, "start", 0.0)), 3),
                        "end": round(float(getattr(seg, "end", 0.0)), 3),
                        "text": seg_text,
                    }
                )

        transcript = " ".join(texts).strip()
        detected = detect_language(transcript) if transcript else "unknown"
        if detected == "unknown":
            info_lang = str(getattr(info, "language", "") or "").lower()
            if info_lang in {"ta", "en"}:
                detected = info_lang
        confidence = float(getattr(info, "language_probability", 0.85) or 0.85)
        confidence = max(0.0, min(1.0, round(confidence, 4)))

        return TranscriptionResult(
            text=transcript,
            language=detected,
            confidence=confidence,
            backend="faster_whisper",
            duration_sec=float(profile["duration_sec"]),
            segments=segments_out,
        )


class ColabHTTPASRBackend(BaseASRBackend):
    """Remote Google Colab / Kaggle GPU ASR client over HTTP multipart POST."""

    def __init__(
        self,
        endpoint_url: str,
        timeout_seconds: float = 60.0,
        sample_rate: int = 16000,
    ) -> None:
        cleaned_url = endpoint_url.strip()
        if not cleaned_url:
            raise VoiceBackendUnavailableError("VOICE_ASR_COLAB_URL is not configured.")
        self.endpoint_url = cleaned_url
        self.timeout_seconds = timeout_seconds
        self.sample_rate = sample_rate

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        wav_bytes = normalize_audio_to_wav_bytes(
            audio_bytes, filename=filename, sample_rate=self.sample_rate
        )
        profile = inspect_wav_bytes(wav_bytes)

        upload_name = Path(filename).with_suffix(".wav").name if filename else "audio.wav"
        try:
            response = httpx.post(
                self.endpoint_url,
                files={"file": (upload_name, io.BytesIO(wav_bytes), "audio/wav")},
                data={"language_hint": (language_hint or "auto")},
                timeout=self.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise VoiceBackendUnavailableError(
                f"Failed to reach remote ASR endpoint {self.endpoint_url}: {exc}"
            ) from exc

        if response.status_code != 200:
            raise VoiceBackendUnavailableError(
                f"Remote ASR endpoint returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise VoiceBackendUnavailableError(
                "Remote ASR endpoint returned invalid JSON payload."
            ) from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise VoiceBackendUnavailableError(
                "Remote ASR response missing required string field 'text'."
            )

        transcript = payload["text"].strip()
        raw_lang = payload.get("language")
        language = (
            raw_lang.strip()
            if isinstance(raw_lang, str) and raw_lang.strip()
            else detect_language(transcript)
        )
        try:
            confidence = float(payload.get("confidence", 0.9))
        except (TypeError, ValueError) as exc:
            raise VoiceBackendUnavailableError(
                "Remote ASR response has invalid 'confidence' value."
            ) from exc
        confidence = max(0.0, min(1.0, confidence))

        raw_segments = payload.get("segments", [])
        if not isinstance(raw_segments, list):
            raise VoiceBackendUnavailableError(
                "Remote ASR response field 'segments' must be a list."
            )

        return TranscriptionResult(
            text=transcript,
            language=language,
            confidence=confidence,
            backend="colab_http",
            duration_sec=float(profile["duration_sec"]),
            segments=[dict(seg) for seg in raw_segments if isinstance(seg, dict)],
        )


def create_asr_backend(
    settings: Settings,
    override: str | None = None,
) -> BaseASRBackend:
    """Instantiate an ASR backend from settings or explicit override."""
    raw_name = override if override is not None else settings.voice_asr_backend
    name = raw_name.strip().lower()
    if name not in ALLOWED_ASR_BACKENDS:
        raise AudioValidationError(
            f"Unknown ASR backend {raw_name!r}; allowed: {sorted(ALLOWED_ASR_BACKENDS)}"
        )

    if name == "auto":
        if settings.voice_asr_colab_url and settings.voice_asr_colab_url.strip():
            return ColabHTTPASRBackend(
                endpoint_url=settings.voice_asr_colab_url,
                timeout_seconds=settings.voice_asr_timeout_seconds,
                sample_rate=settings.audio_target_sample_rate,
            )
        if importlib.util.find_spec("faster_whisper") is not None:
            return FasterWhisperASRBackend(
                model_size=settings.voice_asr_model_size,
                sample_rate=settings.audio_target_sample_rate,
            )
        return LocalFallbackASRBackend(sample_rate=settings.audio_target_sample_rate)

    if name == "local_fallback":
        return LocalFallbackASRBackend(sample_rate=settings.audio_target_sample_rate)

    if name == "colab_http":
        if not settings.voice_asr_colab_url or not settings.voice_asr_colab_url.strip():
            raise VoiceBackendUnavailableError(
                "ASR backend 'colab_http' requested, but VOICE_ASR_COLAB_URL is not configured."
            )
        return ColabHTTPASRBackend(
            endpoint_url=settings.voice_asr_colab_url,
            timeout_seconds=settings.voice_asr_timeout_seconds,
            sample_rate=settings.audio_target_sample_rate,
        )

    # name == "faster_whisper"
    if importlib.util.find_spec("faster_whisper") is None:
        raise VoiceBackendUnavailableError(
            "ASR backend 'faster_whisper' requested, but 'faster_whisper' package is not installed."
        )
    return FasterWhisperASRBackend(
        model_size=settings.voice_asr_model_size,
        sample_rate=settings.audio_target_sample_rate,
    )
