"""Mother AI FastAPI entrypoint."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.v1 import chat, conversations, evaluation, health, memories, personas, voice
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.personas import UnknownPersonaError, get_persona_registry
from app.intelligence.llm import LLMConfigurationError, LLMUnavailableError
from app.voice.audio_utils import (
    AudioFormatError,
    AudioValidationError,
    UploadTooLargeError,
    VoiceBackendUnavailableError,
)

settings = get_settings()
setup_logging(settings.log_level)
get_persona_registry(settings).get(settings.default_persona_id)  # fail at startup, not mid-chat

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Private, local-first multilingual conversational memory AI.",
)


@app.exception_handler(UnknownPersonaError)
async def _unknown_persona_handler(_: Request, exc: UnknownPersonaError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(LLMConfigurationError)
async def _llm_configuration_error_handler(
    _: Request, exc: LLMConfigurationError
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(LLMUnavailableError)
async def _llm_unavailable_error_handler(
    _: Request, exc: LLMUnavailableError
) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(AudioValidationError)
async def _audio_validation_error_handler(_: Request, exc: AudioValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(UploadTooLargeError)
async def _upload_too_large_error_handler(_: Request, exc: UploadTooLargeError) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": str(exc)})


@app.exception_handler(AudioFormatError)
async def _audio_format_error_handler(_: Request, exc: AudioFormatError) -> JSONResponse:
    return JSONResponse(status_code=415, content={"detail": str(exc)})


@app.exception_handler(VoiceBackendUnavailableError)
async def _voice_backend_unavailable_handler(
    _: Request, exc: VoiceBackendUnavailableError
) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


app.include_router(health.router, prefix=settings.api_v1_prefix)
app.include_router(personas.router, prefix=settings.api_v1_prefix)
app.include_router(conversations.router, prefix=settings.api_v1_prefix)
app.include_router(memories.router, prefix=settings.api_v1_prefix)
app.include_router(chat.router, prefix=settings.api_v1_prefix)
app.include_router(voice.router, prefix=settings.api_v1_prefix)
app.include_router(evaluation.router, prefix=settings.api_v1_prefix)


@app.get("/")
def root() -> dict:
    return {
        "app": settings.app_name,
        "version": "0.1.0",
        "health": f"{settings.api_v1_prefix}/health",
    }
