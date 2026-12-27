"""FastAPI dependency providers for Mother AI."""

from __future__ import annotations

from threading import RLock
from typing import Any

from fastapi import Depends, HTTPException, Query, Request

from app.core.config import Settings, get_settings
from app.core.personas import (
    PersonaConfig,
    get_persona_registry,
    normalize_persona_id,
    settings_for_persona,
)
from app.intelligence.chat_service import (
    ChatService,
    Phase3VoiceChatResponder,
    build_chat_service,
)
from app.intelligence.llm import (
    BaseLLMClient,
    LLMConfigurationError,
    LocalFallbackLLMClient,
    create_llm_client,
)
from app.intelligence.personality import load_personality_config
from app.memory.embeddings import BaseEmbedder, create_embedder
from app.memory.memory_manager import MemoryManager
from app.voice.asr import BaseASRBackend, create_asr_backend
from app.voice.chat_responder import BaseVoiceChatResponder, PlaceholderPhase3Responder
from app.voice.tts import BaseTTSBackend, create_tts_backend

# Requests run in threads; the lock keeps two first requests from loading BGE-M3 twice.
_cache_lock = RLock()
_embedder: BaseEmbedder | None = None
_memory_managers: dict[str, MemoryManager] = {}
_llm_clients: dict[tuple[Any, ...], BaseLLMClient] = {}


async def _body_persona_id(request: Request) -> str | None:
    """Read persona_id from a JSON or form body. Starlette caches the body for the endpoint."""
    if request.method != "POST":
        return None
    media_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    try:
        if media_type == "application/json":
            body: Any = await request.json()
        elif media_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
            body = await request.form()
        else:
            return None
    except Exception:  # the endpoint reports malformed bodies itself
        return None
    value = body.get("persona_id") if hasattr(body, "get") else None
    return value if isinstance(value, str) else None


async def get_request_persona(
    request: Request,
    persona_id: str | None = Query(
        default=None, description="Whose memories and voice to use. Defaults to 'mother'."
    ),
) -> PersonaConfig:
    """Resolve the persona of a request from its query string or body."""
    in_body = await _body_persona_id(request)
    given = {normalize_persona_id(value) for value in (persona_id, in_body) if value is not None}
    if len(given) > 1:
        raise HTTPException(
            status_code=400, detail="persona_id differs between the query string and the body."
        )
    settings = get_settings()
    return get_persona_registry(settings).get(given.pop() if given else settings.default_persona_id)


def get_memory_manager(persona: PersonaConfig = Depends(get_request_persona)) -> MemoryManager:
    """Return the persona's live MemoryManager. All personas share one embedding model."""
    global _embedder
    with _cache_lock:
        manager = _memory_managers.get(persona.persona_id)
        if manager is None:
            settings = settings_for_persona(get_settings(), persona)
            if _embedder is None:
                _embedder = create_embedder(
                    backend=settings.embedding_backend,
                    model_name=settings.embedding_model,
                    dense_dim=settings.embedding_dense_dim,
                    use_fp16=settings.embedding_use_fp16,
                )
            manager = MemoryManager.from_settings(settings, use_in_memory=False, embedder=_embedder)
            _memory_managers[persona.persona_id] = manager
        return manager


def clear_memory_manager_cache() -> None:
    """Reset cached managers, embedder, and LLM clients (useful when settings change in tests)."""
    global _embedder
    with _cache_lock:
        _memory_managers.clear()
        _llm_clients.clear()
        _embedder = None


def get_chat_settings() -> Settings:
    """FastAPI dependency returning Settings for Phase 3 chat endpoints."""
    return get_settings()


def get_persona_chat_settings(
    settings: Settings = Depends(get_chat_settings),
    persona: PersonaConfig = Depends(get_request_persona),
) -> Settings:
    """Chat settings that point only at the requested persona's data."""
    return settings_for_persona(settings, persona)


def get_llm_client(
    settings: Settings = Depends(get_persona_chat_settings),
) -> BaseLLMClient:
    """Return the configured LLM client, shared by all personas."""
    key = (
        settings.llm_provider,
        settings.llm_model,
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_timeout_seconds,
        settings.llm_temperature,
        settings.llm_max_tokens,
    )
    with _cache_lock:
        client = _llm_clients.get(key)
        if client is None:
            personality = load_personality_config(settings.personality_config_path)
            client = create_llm_client(settings, personality=personality)
            # The offline fallback speaks with a personality, so it must not be shared.
            if not isinstance(client, LocalFallbackLLMClient):
                _llm_clients[key] = client
        return client


def get_chat_service(
    settings: Settings = Depends(get_persona_chat_settings),
    memory_manager: MemoryManager = Depends(get_memory_manager),
    llm_client: BaseLLMClient = Depends(get_llm_client),
    persona: PersonaConfig = Depends(get_request_persona),
) -> ChatService:
    """FastAPI dependency returning the requested persona's ChatService."""
    return build_chat_service(
        memory_manager, llm_client, settings=settings, persona_id=persona.persona_id
    )


def get_voice_settings() -> Settings:
    """FastAPI dependency returning Settings for Phase 4 voice endpoints."""
    return get_settings()


def get_persona_voice_settings(
    settings: Settings = Depends(get_voice_settings),
    persona: PersonaConfig = Depends(get_request_persona),
) -> Settings:
    """Voice settings that point only at the requested persona's clips and outputs."""
    return settings_for_persona(settings, persona)


def get_asr_backend(
    settings: Settings = Depends(get_voice_settings),
) -> BaseASRBackend:
    """FastAPI dependency returning the configured Phase 4 ASR backend."""
    return create_asr_backend(settings)


def get_tts_backend(
    settings: Settings = Depends(get_voice_settings),
) -> BaseTTSBackend:
    """FastAPI dependency returning the configured Phase 4 TTS backend."""
    return create_tts_backend(settings)


def get_voice_chat_responder(
    settings: Settings = Depends(get_persona_voice_settings),
    persona: PersonaConfig = Depends(get_request_persona),
) -> BaseVoiceChatResponder:
    """FastAPI dependency returning the configured voice responder ('placeholder' or 'phase3')."""
    mode = (settings.voice_chat_responder or "placeholder").strip().lower()
    if mode == "placeholder":
        return PlaceholderPhase3Responder()
    if mode == "phase3":
        return Phase3VoiceChatResponder(
            get_chat_service(settings, get_memory_manager(persona), get_llm_client(settings), persona)
        )
    raise LLMConfigurationError(
        f"Unsupported VOICE_CHAT_RESPONDER {settings.voice_chat_responder!r}; expected 'placeholder' or 'phase3'."
    )
