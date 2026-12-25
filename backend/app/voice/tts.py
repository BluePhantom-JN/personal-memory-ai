"""Text-to-speech (TTS) backends, safe output persistence, and CLI entry point."""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
from typing import Any
import uuid

import httpx
from tqdm import tqdm

from app.core.config import Settings, get_settings
from app.ingestion.text_processor import detect_language
from app.voice.audio_utils import (
    AudioFormatError,
    AudioValidationError,
    UploadTooLargeError,
    VoiceBackendUnavailableError,
    assert_safe_output_path,
    inspect_wav_bytes,
    normalize_audio_to_wav_bytes,
    read_file_bounded,
    synthesize_local_speech_wav,
)

ALLOWED_TTS_BACKENDS: frozenset[str] = frozenset(
    {"auto", "local_fallback", "colab_http", "indicf5", "indic_speak"}
)
ALLOWED_TTS_LANGUAGES: frozenset[str] = frozenset({"auto", "ta", "en", "ta-en"})


@dataclass(slots=True)
class SynthesisResult:
    """Normalized TTS output across local fallback and remote GPU backends."""

    audio_bytes: bytes
    sample_rate: int
    channels: int
    sample_width: int
    duration_sec: float
    language: str
    backend: str
    model_name: str
    reference_used: bool
    memory_type: str = "generated"
    ai_generated: bool = True
    ai_generated_label: str = "AI-generated"


def _resolve_tts_text_and_language(text: str, language: str) -> tuple[str, str]:
    cleaned = (text or "").strip()
    if not cleaned:
        raise AudioValidationError("Synthesis text must not be empty.")
    lang_norm = (language or "auto").strip().lower()
    if lang_norm not in ALLOWED_TTS_LANGUAGES:
        raise AudioValidationError(
            f"Unsupported TTS language {language!r}; allowed: {sorted(ALLOWED_TTS_LANGUAGES)}"
        )
    if lang_norm == "auto":
        detected = detect_language(cleaned)
        return cleaned, ("en" if detected == "unknown" else detected)
    return cleaned, lang_norm


def _load_reference_audio(
    *,
    reference_audio_bytes: bytes | None,
    reference_filename: str | None,
    reference_audio_path: Path | None,
    sample_rate: int,
    max_upload_bytes: int,
) -> tuple[bytes | None, dict[str, Any] | None, str | None, bool]:
    if reference_audio_bytes is not None:
        if len(reference_audio_bytes) == 0:
            raise AudioValidationError("Uploaded reference audio is empty.")
        if len(reference_audio_bytes) > max_upload_bytes:
            raise UploadTooLargeError(
                f"Reference audio exceeds maximum allowed size of {max_upload_bytes} bytes."
            )
        wav_bytes = normalize_audio_to_wav_bytes(
            reference_audio_bytes,
            filename=reference_filename,
            sample_rate=sample_rate,
        )
        profile = inspect_wav_bytes(wav_bytes)
        upload_name = (
            Path(reference_filename).with_suffix(".wav").name
            if reference_filename
            else "reference.wav"
        )
        return wav_bytes, profile, upload_name, True

    if reference_audio_path is not None:
        ref_path = Path(reference_audio_path)
        raw_bytes = read_file_bounded(ref_path, max_upload_bytes)
        if len(raw_bytes) == 0:
            raise AudioValidationError(f"Reference audio file is empty: {ref_path}")
        wav_bytes = normalize_audio_to_wav_bytes(
            raw_bytes,
            filename=ref_path.name,
            sample_rate=sample_rate,
        )
        profile = inspect_wav_bytes(wav_bytes)
        upload_name = ref_path.with_suffix(".wav").name
        return wav_bytes, profile, upload_name, True

    return None, None, None, False


def resolve_reference_text(
    reference_text: str | None,
    reference_audio_path: Path | None,
) -> str:
    """Return the reference clip transcript: explicit text, else a same-named `.txt` sidecar."""
    if reference_text and reference_text.strip():
        return reference_text.strip()
    if reference_audio_path is not None:
        sidecar = Path(reference_audio_path).with_suffix(".txt")
        if sidecar.is_file():
            try:
                return sidecar.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeDecodeError) as exc:
                raise AudioValidationError(
                    f"Unable to read reference transcript {sidecar}: {exc}"
                ) from exc
    return ""


class BaseTTSBackend(ABC):
    """Abstract text-to-speech backend interface."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        language: str = "auto",
        reference_audio_bytes: bytes | None = None,
        reference_filename: str | None = None,
        reference_audio_path: Path | None = None,
        reference_text: str | None = None,
    ) -> SynthesisResult:
        """Synthesize text into playable 16-bit PCM WAV bytes."""


class LocalFallbackTTSBackend(BaseTTSBackend):
    """CPU-only immediate acoustic speech synthesizer conditioned on optional reference audio."""

    def __init__(
        self,
        sample_rate: int = 16000,
        max_upload_bytes: int = 26214400,
    ) -> None:
        self.sample_rate = sample_rate
        self.max_upload_bytes = max_upload_bytes

    def synthesize(
        self,
        text: str,
        *,
        language: str = "auto",
        reference_audio_bytes: bytes | None = None,
        reference_filename: str | None = None,
        reference_audio_path: Path | None = None,
        reference_text: str | None = None,
    ) -> SynthesisResult:
        cleaned_text, resolved_lang = _resolve_tts_text_and_language(text, language)
        _, ref_profile, _, ref_used = _load_reference_audio(
            reference_audio_bytes=reference_audio_bytes,
            reference_filename=reference_filename,
            reference_audio_path=reference_audio_path,
            sample_rate=self.sample_rate,
            max_upload_bytes=self.max_upload_bytes,
        )

        wav_bytes = synthesize_local_speech_wav(
            cleaned_text,
            resolved_lang,
            sample_rate=self.sample_rate,
            reference_profile=ref_profile,
        )
        metrics = inspect_wav_bytes(wav_bytes)
        return SynthesisResult(
            audio_bytes=wav_bytes,
            sample_rate=int(metrics["sample_rate"]),
            channels=int(metrics["channels"]),
            sample_width=int(metrics["sample_width"]),
            duration_sec=float(metrics["duration_sec"]),
            language=resolved_lang,
            backend="local_fallback",
            model_name="local_fallback_acoustic",
            reference_used=ref_used,
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
        )


class ColabHTTPTTSBackend(BaseTTSBackend):
    """Remote Google Colab / Kaggle GPU TTS client (IndicF5 / Indic-Speak) over HTTP."""

    def __init__(
        self,
        endpoint_url: str,
        model_name: str = "indicf5",
        timeout_seconds: float = 60.0,
        sample_rate: int = 16000,
        max_upload_bytes: int = 26214400,
    ) -> None:
        cleaned_url = endpoint_url.strip()
        if not cleaned_url:
            raise VoiceBackendUnavailableError("VOICE_TTS_COLAB_URL is not configured.")
        self.endpoint_url = cleaned_url
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.sample_rate = sample_rate
        self.max_upload_bytes = max_upload_bytes

    def synthesize(
        self,
        text: str,
        *,
        language: str = "auto",
        reference_audio_bytes: bytes | None = None,
        reference_filename: str | None = None,
        reference_audio_path: Path | None = None,
        reference_text: str | None = None,
    ) -> SynthesisResult:
        cleaned_text, resolved_lang = _resolve_tts_text_and_language(text, language)
        ref_wav, _, ref_upload_name, ref_used = _load_reference_audio(
            reference_audio_bytes=reference_audio_bytes,
            reference_filename=reference_filename,
            reference_audio_path=reference_audio_path,
            sample_rate=self.sample_rate,
            max_upload_bytes=self.max_upload_bytes,
        )

        files: dict[str, tuple[str, io.BytesIO, str]] | None = None
        if ref_wav is not None:
            files = {
                "reference_audio": (
                    ref_upload_name or "reference.wav",
                    io.BytesIO(ref_wav),
                    "audio/wav",
                )
            }

        form_data = {
            "text": cleaned_text,
            "language": resolved_lang,
            "model": self.model_name,
        }
        if ref_wav is not None:
            # An uploaded clip replaces reference_audio_path, so never use that path's sidecar.
            sidecar_path = None if reference_audio_bytes is not None else reference_audio_path
            ref_text = resolve_reference_text(reference_text, sidecar_path)
            if ref_text:
                form_data["reference_text"] = ref_text

        try:
            response = httpx.post(
                self.endpoint_url,
                data=form_data,
                files=files,
                timeout=self.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise VoiceBackendUnavailableError(
                f"Failed to reach remote TTS endpoint {self.endpoint_url}: {exc}"
            ) from exc

        if response.status_code != 200:
            raise VoiceBackendUnavailableError(
                f"Remote TTS endpoint returned HTTP {response.status_code}: {response.text[:300]}"
            )

        content_type = (response.headers.get("content-type") or "").lower()
        model_used = self.model_name
        if "audio/wav" in content_type or "audio/x-wav" in content_type or "audio/wave" in content_type:
            wav_bytes = response.content
        else:
            try:
                payload = response.json()
            except ValueError as exc:
                raise VoiceBackendUnavailableError(
                    "Remote TTS endpoint returned neither audio/wav nor valid JSON."
                ) from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("audio_base64"), str):
                raise VoiceBackendUnavailableError(
                    "Remote TTS JSON response missing required 'audio_base64' string."
                )
            try:
                wav_bytes = base64.b64decode(payload["audio_base64"], validate=True)
            except ValueError as exc:
                raise VoiceBackendUnavailableError(
                    "Remote TTS response contained invalid base64 audio."
                ) from exc
            if isinstance(payload.get("model_name"), str) and payload["model_name"].strip():
                model_used = payload["model_name"].strip()

        try:
            metrics = inspect_wav_bytes(wav_bytes)
        except AudioFormatError as exc:
            raise VoiceBackendUnavailableError(
                f"Remote TTS endpoint returned invalid WAV payload: {exc}"
            ) from exc

        return SynthesisResult(
            audio_bytes=wav_bytes,
            sample_rate=int(metrics["sample_rate"]),
            channels=int(metrics["channels"]),
            sample_width=int(metrics["sample_width"]),
            duration_sec=float(metrics["duration_sec"]),
            language=resolved_lang,
            backend="colab_http",
            model_name=model_used,
            reference_used=ref_used,
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
        )


def create_tts_backend(
    settings: Settings,
    override: str | None = None,
) -> BaseTTSBackend:
    """Instantiate a TTS backend from settings or explicit override."""
    raw_name = override if override is not None else settings.voice_tts_backend
    name = raw_name.strip().lower()
    if name not in ALLOWED_TTS_BACKENDS:
        raise AudioValidationError(
            f"Unknown TTS backend {raw_name!r}; allowed: {sorted(ALLOWED_TTS_BACKENDS)}"
        )

    if name == "auto":
        if settings.voice_tts_colab_url and settings.voice_tts_colab_url.strip():
            return ColabHTTPTTSBackend(
                endpoint_url=settings.voice_tts_colab_url,
                model_name=settings.voice_tts_model,
                timeout_seconds=settings.voice_tts_timeout_seconds,
                sample_rate=settings.voice_tts_default_sample_rate,
                max_upload_bytes=settings.voice_max_upload_bytes,
            )
        return LocalFallbackTTSBackend(
            sample_rate=settings.voice_tts_default_sample_rate,
            max_upload_bytes=settings.voice_max_upload_bytes,
        )

    if name == "local_fallback":
        return LocalFallbackTTSBackend(
            sample_rate=settings.voice_tts_default_sample_rate,
            max_upload_bytes=settings.voice_max_upload_bytes,
        )

    # Explicit remote/GPU backends: colab_http, indicf5, indic_speak
    if not settings.voice_tts_colab_url or not settings.voice_tts_colab_url.strip():
        raise VoiceBackendUnavailableError(
            f"TTS backend {name!r} requested, but VOICE_TTS_COLAB_URL is not configured."
        )
    model_name = settings.voice_tts_model if name == "colab_http" else name
    return ColabHTTPTTSBackend(
        endpoint_url=settings.voice_tts_colab_url,
        model_name=model_name,
        timeout_seconds=settings.voice_tts_timeout_seconds,
        sample_rate=settings.voice_tts_default_sample_rate,
        max_upload_bytes=settings.voice_max_upload_bytes,
    )


def save_synthesized_audio(
    result: SynthesisResult,
    output_dir: Path,
    *,
    source_text: str,
    settings: Settings | None = None,
    audio_id: str | None = None,
    output_wav_path: Path | None = None,
) -> tuple[str, Path, Path]:
    """Persist synthesized WAV and mandatory AI-generated sidecar JSON safely outside data/raw."""
    resolved_audio_id = audio_id or f"voice_{uuid.uuid4().hex[:12]}"
    raw_dirs: tuple[Path, ...]
    if settings is not None:
        raw_dirs = (settings.raw_audio_dir, settings.raw_text_dir, Path("./data/raw"))
    else:
        raw_dirs = (Path("./data/raw"),)

    if output_wav_path is not None:
        wav_path = Path(output_wav_path)
        json_path = wav_path.with_suffix(".json")
    else:
        wav_path = Path(output_dir) / f"{resolved_audio_id}.wav"
        json_path = Path(output_dir) / f"{resolved_audio_id}.json"

    assert_safe_output_path(wav_path, raw_dirs=raw_dirs)
    assert_safe_output_path(json_path, raw_dirs=raw_dirs)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    wav_path.write_bytes(result.audio_bytes)
    metadata = {
        "audio_id": resolved_audio_id,
        "ai_generated": bool(result.ai_generated),
        "ai_generated_label": result.ai_generated_label,
        "memory_type": result.memory_type,
        "language": result.language,
        "backend": result.backend,
        "model_name": result.model_name,
        "duration_sec": result.duration_sec,
        "sample_rate": result.sample_rate,
        "channels": result.channels,
        "reference_used": result.reference_used,
        "text": source_text,
        "output_wav": str(wav_path.as_posix()),
    }
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return resolved_audio_id, wav_path, json_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize AI-generated Mother AI voice audio from text and optional reference clip."
    )
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize.")
    parser.add_argument(
        "--ref",
        "--reference-audio",
        dest="reference_audio",
        type=Path,
        default=None,
        help="Optional read-only path to a reference audio clip.",
    )
    parser.add_argument(
        "--ref-text",
        dest="reference_text",
        type=str,
        default=None,
        help="Exact words spoken in the reference clip (default: same-named .txt next to --ref).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="auto",
        choices=["auto", "ta", "en", "ta-en"],
        help="Target language or auto-detect.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output WAV path (sidecar JSON written next to it). Never under data/raw/.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["auto", "local_fallback", "colab_http", "indicf5", "indic_speak"],
        help="TTS backend override.",
    )
    parser.add_argument(
        "--colab-url",
        type=str,
        default=None,
        help="Optional remote Colab/Kaggle TTS endpoint URL override.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.colab_url:
        settings = settings.model_copy(update={"voice_tts_colab_url": args.colab_url})

    ref_path = args.reference_audio or settings.voice_default_reference_audio

    try:
        with tqdm(
            total=3,
            desc="TTS synthesis",
            unit="step",
            leave=False,
            dynamic_ncols=True,
        ) as pbar:
            pbar.set_postfix_str("init backend", refresh=False)
            backend = create_tts_backend(settings, override=args.backend)
            pbar.update(1)

            pbar.set_postfix_str("synthesizing", refresh=False)
            result = backend.synthesize(
                args.text,
                language=args.language,
                reference_audio_path=ref_path,
                reference_text=args.reference_text,
            )
            pbar.update(1)

            pbar.set_postfix_str("saving wav", refresh=False)
            audio_id, wav_path, json_path = save_synthesized_audio(
                result,
                settings.voice_output_dir,
                source_text=args.text.strip(),
                settings=settings,
                output_wav_path=args.out,
            )
            pbar.update(1)
    except (
        AudioValidationError,
        AudioFormatError,
        UploadTooLargeError,
        VoiceBackendUnavailableError,
    ) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc

    summary = {
        "audio_id": audio_id,
        "ai_generated": result.ai_generated,
        "ai_generated_label": result.ai_generated_label,
        "memory_type": result.memory_type,
        "language": result.language,
        "backend": result.backend,
        "model_name": result.model_name,
        "duration_sec": result.duration_sec,
        "sample_rate": result.sample_rate,
        "reference_used": result.reference_used,
        "output_wav": str(wav_path.as_posix()),
        "metadata_json": str(json_path.as_posix()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
