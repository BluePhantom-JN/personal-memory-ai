"""FastAPI Phase 4 voice endpoints (TTS synthesis, audio playback, and /chat/voice)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
import httpx
from pydantic import ValidationError
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import ApiException
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.api.deps import (
    get_asr_backend,
    get_persona_voice_settings,
    get_request_persona,
    get_tts_backend,
    get_voice_chat_responder,
)
from app.core.config import Settings
from app.core.personas import DEFAULT_PERSONA_ID, PersonaConfig
from app.schemas.voice import (
    VoiceChatResponse,
    VoiceLanguage,
    VoiceSynthesizeRequest,
    VoiceSynthesizeResponse,
)
from app.voice.asr import BaseASRBackend, create_asr_backend
from app.voice.audio_utils import (
    AudioFormatError,
    AudioValidationError,
    UploadTooLargeError,
    VoiceBackendUnavailableError,
    read_upload_bounded,
)
from app.voice.chat_responder import BaseVoiceChatResponder
from app.voice.tts import (
    BaseTTSBackend,
    LocalFallbackTTSBackend,
    create_tts_backend,
    save_synthesized_audio,
)

router = APIRouter(tags=["voice"])

_AUDIO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_AI_GENERATED_WAV_HEADERS: dict[str, str] = {
    "X-Mother-AI-Generated": "true",
    "X-Mother-AI-Label": "AI-generated",
    "X-Mother-AI-Memory-Type": "generated",
}


def _wav_headers(persona: PersonaConfig) -> dict[str, str]:
    return {**_AI_GENERATED_WAV_HEADERS, "X-Mother-AI-Persona": persona.persona_id}


def _audio_url(settings: Settings, persona: PersonaConfig, audio_id: str) -> str:
    url = f"{settings.api_v1_prefix}/voice/audio/{audio_id}"
    if persona.persona_id == settings.default_persona_id:
        return url
    return f"{url}?persona_id={persona.persona_id}"


def _require_own_voice(persona: PersonaConfig, tts: BaseTTSBackend, has_reference: bool) -> None:
    """Refuse a cloning backend without this persona's clip: it would use another person's voice."""
    if (
        has_reference
        or persona.persona_id == DEFAULT_PERSONA_ID
        or isinstance(tts, LocalFallbackTTSBackend)
    ):
        return
    raise AudioValidationError(
        f"No reference voice clip for '{persona.display_name}'. Export one with "
        f"`python -m app.voice.dataset_exporter --speaker {persona.primary_speaker}`."
    )


def _raise_http_for_voice_error(exc: Exception) -> NoReturn:
    if isinstance(exc, UploadTooLargeError):
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    if isinstance(exc, AudioFormatError):
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    if isinstance(exc, VoiceBackendUnavailableError):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, AudioValidationError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, ValidationError):
        raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
    raise exc


async def _read_optional_reference_upload(
    upload: Any,
    max_upload_bytes: int,
) -> tuple[bytes | None, str | None]:
    if upload is None:
        return None, None

    if isinstance(upload, str):
        if not upload.strip():
            return None, None
        raise HTTPException(
            status_code=422,
            detail="reference_audio must be a file upload; use reference_audio_path for local paths.",
        )

    if not isinstance(upload, StarletteUploadFile) and not hasattr(upload, "read"):
        raise HTTPException(status_code=422, detail="Invalid reference_audio form field.")

    try:
        ref_bytes = await read_upload_bounded(upload.read, max_upload_bytes)
    except UploadTooLargeError as exc:
        _raise_http_for_voice_error(exc)

    filename = getattr(upload, "filename", None)
    has_filename = bool(isinstance(filename, str) and filename.strip())
    if len(ref_bytes) == 0:
        if has_filename:
            raise HTTPException(status_code=422, detail="Uploaded reference_audio file is empty.")
        return None, None

    return ref_bytes, filename if has_filename else "reference.wav"


def _validate_reference_file_path(ref_path: Path, max_bytes: int) -> None:
    try:
        if not ref_path.exists() or not ref_path.is_file():
            raise AudioValidationError(
                f"Reference audio file does not exist or is not a regular file: {ref_path}"
            )
        file_size = ref_path.stat().st_size
    except OSError as exc:
        raise AudioValidationError(f"Unable to access reference audio file {ref_path}: {exc}") from exc

    if file_size > max_bytes:
        raise UploadTooLargeError(
            f"Reference audio file {ref_path} ({file_size} bytes) exceeds limit of {max_bytes} bytes."
        )
    if file_size == 0:
        raise AudioValidationError(f"Reference audio file is empty: {ref_path}")


def _resolve_reference_inputs(
    *,
    uploaded_bytes: bytes | None,
    uploaded_filename: str | None,
    reference_audio_path: str | None,
    settings: Settings,
) -> tuple[bytes | None, str | None, Path | None]:
    if uploaded_bytes is not None:
        return uploaded_bytes, uploaded_filename, None

    if reference_audio_path is not None:
        candidate = Path(reference_audio_path)
        _validate_reference_file_path(candidate, settings.voice_max_upload_bytes)
        return None, None, candidate

    if settings.voice_default_reference_audio is not None:
        candidate = Path(settings.voice_default_reference_audio)
        _validate_reference_file_path(candidate, settings.voice_max_upload_bytes)
        return None, None, candidate

    return None, None, None


async def _parse_synthesize_request(
    request: Request,
    settings: Settings,
) -> tuple[VoiceSynthesizeRequest, bytes | None, str | None]:
    raw_ct = request.headers.get("content-type") or ""
    media_type = raw_ct.split(";", 1)[0].strip().lower()

    if media_type == "application/json":
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {exc}") from exc

        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object.")

        try:
            req = VoiceSynthesizeRequest.model_validate(payload)
        except ValidationError as exc:
            _raise_http_for_voice_error(exc)
        return req, None, None

    if media_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid form payload: {exc}") from exc

        form_payload: dict[str, Any] = {}
        for field_name in (
            "text",
            "persona_id",
            "language",
            "reference_audio_path",
            "reference_text",
            "response_format",
            "backend",
        ):
            if field_name in form:
                value = form.get(field_name)
                if isinstance(value, StarletteUploadFile) or (
                    value is not None and not isinstance(value, str)
                ):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Form field '{field_name}' must be a text value.",
                    )
                form_payload[field_name] = value

        try:
            req = VoiceSynthesizeRequest.model_validate(form_payload)
        except ValidationError as exc:
            _raise_http_for_voice_error(exc)

        ref_bytes, ref_filename = await _read_optional_reference_upload(
            form.get("reference_audio"),
            settings.voice_max_upload_bytes,
        )
        return req, ref_bytes, ref_filename

    raise HTTPException(
        status_code=415,
        detail=f"Unsupported Content-Type {media_type!r}; expected application/json, multipart/form-data, or application/x-www-form-urlencoded.",
    )


@router.post("/voice/synthesize", response_model=VoiceSynthesizeResponse)
async def synthesize_voice(
    request: Request,
    settings: Settings = Depends(get_persona_voice_settings),
    persona: PersonaConfig = Depends(get_request_persona),
    tts_backend: BaseTTSBackend = Depends(get_tts_backend),
) -> Response | VoiceSynthesizeResponse:
    """Synthesize speech from text and optional reference audio clip."""
    req, uploaded_ref_bytes, uploaded_ref_filename = await _parse_synthesize_request(
        request, settings
    )

    try:
        ref_bytes, ref_filename, ref_path = _resolve_reference_inputs(
            uploaded_bytes=uploaded_ref_bytes,
            uploaded_filename=uploaded_ref_filename,
            reference_audio_path=req.reference_audio_path,
            settings=settings,
        )
        active_tts = (
            create_tts_backend(settings, override=req.backend)
            if req.backend is not None
            else tts_backend
        )
        _require_own_voice(persona, active_tts, ref_bytes is not None or ref_path is not None)
        result = await run_in_threadpool(
            active_tts.synthesize,
            req.text,
            language=req.language,
            reference_audio_bytes=ref_bytes,
            reference_filename=ref_filename,
            reference_audio_path=ref_path,
            reference_text=req.reference_text,
        )
        audio_id, _, _ = await run_in_threadpool(
            save_synthesized_audio,
            result,
            settings.voice_output_dir,
            source_text=req.text,
            settings=settings,
        )
    except (
        AudioValidationError,
        AudioFormatError,
        UploadTooLargeError,
        VoiceBackendUnavailableError,
        ValidationError,
    ) as exc:
        _raise_http_for_voice_error(exc)

    if req.response_format == "wav":
        return Response(
            content=result.audio_bytes,
            media_type="audio/wav",
            headers=_wav_headers(persona),
        )

    return VoiceSynthesizeResponse(
        persona_id=persona.persona_id,
        audio_id=audio_id,
        synthesized_audio_url=_audio_url(settings, persona, audio_id),
        audio_base64=base64.b64encode(result.audio_bytes).decode("ascii"),
        audio_format="wav",
        sample_rate=result.sample_rate,
        channels=result.channels,
        duration_sec=result.duration_sec,
        language=result.language,
        reference_used=result.reference_used,
        backend=result.backend,
        model_name=result.model_name,
        memory_type="generated",
        ai_generated=True,
        ai_generated_label="AI-generated",
    )


@router.get("/voice/audio/{audio_id}")
async def get_synthesized_audio(
    audio_id: str,
    settings: Settings = Depends(get_persona_voice_settings),
    persona: PersonaConfig = Depends(get_request_persona),
) -> Response:
    """Serve a previously synthesized AI-generated WAV file by audio_id."""
    if not _AUDIO_ID_PATTERN.fullmatch(audio_id):
        raise HTTPException(status_code=400, detail="Invalid audio_id format.")

    output_dir = settings.voice_output_dir.resolve()
    wav_path = (output_dir / f"{audio_id}.wav").resolve()
    if wav_path.parent != output_dir:
        raise HTTPException(status_code=400, detail="Invalid audio_id path.")
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail=f"Synthesized audio '{audio_id}' not found.")

    try:
        wav_bytes = await run_in_threadpool(wav_path.read_bytes)
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"Unable to read audio '{audio_id}'.") from exc

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers=_wav_headers(persona),
    )


@router.post("/chat/voice", response_model=VoiceChatResponse)
async def chat_voice(
    audio: UploadFile = File(...),
    language: VoiceLanguage = Form("auto"),
    reference_audio: UploadFile | None = File(None),
    reference_audio_path: str | None = Form(None),
    reference_text: str | None = Form(None, max_length=1000),
    asr_backend_name: str | None = Form(None, alias="asr_backend"),
    tts_backend_name: str | None = Form(None, alias="tts_backend"),
    settings: Settings = Depends(get_persona_voice_settings),
    persona: PersonaConfig = Depends(get_request_persona),
    asr_backend: BaseASRBackend = Depends(get_asr_backend),
    tts_backend: BaseTTSBackend = Depends(get_tts_backend),
    responder: BaseVoiceChatResponder = Depends(get_voice_chat_responder),
) -> VoiceChatResponse:
    """Run ASR -> replaceable Phase 3 placeholder responder -> TTS synthesis."""
    try:
        audio_bytes = await read_upload_bounded(audio.read, settings.voice_max_upload_bytes)
    except UploadTooLargeError as exc:
        _raise_http_for_voice_error(exc)

    if len(audio_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded audio file is empty.")

    uploaded_ref_bytes, uploaded_ref_filename = await _read_optional_reference_upload(
        reference_audio,
        settings.voice_max_upload_bytes,
    )

    cleaned_ref_path = (
        reference_audio_path.strip()
        if isinstance(reference_audio_path, str) and reference_audio_path.strip()
        else None
    )
    asr_override = (
        asr_backend_name.strip()
        if isinstance(asr_backend_name, str) and asr_backend_name.strip()
        else None
    )
    tts_override = (
        tts_backend_name.strip()
        if isinstance(tts_backend_name, str) and tts_backend_name.strip()
        else None
    )

    try:
        ref_bytes, ref_filename, ref_path = _resolve_reference_inputs(
            uploaded_bytes=uploaded_ref_bytes,
            uploaded_filename=uploaded_ref_filename,
            reference_audio_path=cleaned_ref_path,
            settings=settings,
        )
        active_asr = (
            create_asr_backend(settings, override=asr_override)
            if asr_override is not None
            else asr_backend
        )
        active_tts = (
            create_tts_backend(settings, override=tts_override)
            if tts_override is not None
            else tts_backend
        )

        _require_own_voice(persona, active_tts, ref_bytes is not None or ref_path is not None)
        transcription = await run_in_threadpool(
            active_asr.transcribe,
            audio_bytes,
            filename=audio.filename,
            language_hint=language,
        )
        try:
            reply = await run_in_threadpool(
                responder.respond,
                transcription.text,
                transcription.language,
            )
        except (PyMongoError, httpx.HTTPError, ApiException, ConnectionError, TimeoutError) as exc:
            raise HTTPException(
                status_code=503, detail=f"Memory store unavailable: {exc}"
            ) from exc
        synthesis = await run_in_threadpool(
            active_tts.synthesize,
            reply.reply_text,
            language=reply.language,
            reference_audio_bytes=ref_bytes,
            reference_filename=ref_filename,
            reference_audio_path=ref_path,
            reference_text=reference_text,
        )
        audio_id, _, _ = await run_in_threadpool(
            save_synthesized_audio,
            synthesis,
            settings.voice_output_dir,
            source_text=reply.reply_text,
            settings=settings,
        )
    except (
        AudioValidationError,
        AudioFormatError,
        UploadTooLargeError,
        VoiceBackendUnavailableError,
        ValidationError,
    ) as exc:
        _raise_http_for_voice_error(exc)

    return VoiceChatResponse(
        persona_id=persona.persona_id,
        transcript=transcription.text,
        detected_language=transcription.language,
        asr_backend=transcription.backend,
        asr_confidence=transcription.confidence,
        ai_text=reply.reply_text,
        sources=reply.sources,
        responder_mode=reply.responder_mode,
        audio_id=audio_id,
        synthesized_audio_url=_audio_url(settings, persona, audio_id),
        audio_base64=base64.b64encode(synthesis.audio_bytes).decode("ascii"),
        audio_format="wav",
        sample_rate=synthesis.sample_rate,
        duration_sec=synthesis.duration_sec,
        tts_backend=synthesis.backend,
        tts_model=synthesis.model_name,
        reference_used=synthesis.reference_used,
        memory_type="generated",
        ai_generated=True,
        ai_generated_label="AI-generated",
    )
