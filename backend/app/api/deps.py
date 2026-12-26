"""FastAPI dependency providers for Mother AI."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.intelligence.chat_service import (
    ChatService,
    Phase3VoiceChatResponder,
    build_chat_service,
)
from app.intelligence.llm import BaseLLMClient, LLMConfigurationError, create_llm_client
from app.intelligence.personality import load_personality_config
from app.memory.memory_manager import MemoryManager
from app.voice.asr import BaseASRBackend, create_asr_backend
from app.voice.chat_responder import BaseVoiceChatResponder, PlaceholderPhase3Responder
from app.voice.tts import BaseTTSBackend, create_tts_backend


@lru_cache(maxsize=1)
def _get_cached_memory_manager() -> MemoryManager:
    """Create and cache the live MemoryManager without silent in-memory fallback."""
    settings = get_settings()
    return MemoryManager.from_settings(settings, use_in_memory=False)


def get_memory_manager() -> MemoryManager:
    """FastAPI dependency returning the configured MemoryManager instance."""
    return _get_cached_memory_manager()


def clear_memory_manager_cache() -> None:
    """Reset the cached MemoryManager (useful when settings change in tests)."""
    _get_cached_memory_manager.cache_clear()


def get_chat_settings() -> Settings:
    """FastAPI dependency returning Settings for Phase 3 chat endpoints."""
    return get_settings()


def get_llm_client(
    settings: Settings = Depends(get_chat_settings),
) -> BaseLLMClient:
    """FastAPI dependency returning the configured Phase 3 LLM client."""
    personality = load_personality_config(settings.personality_config_path)
    return create_llm_client(settings, personality=personality)


def get_chat_service(
    settings: Settings = Depends(get_chat_settings),
    memory_manager: MemoryManager = Depends(get_memory_manager),
    llm_client: BaseLLMClient = Depends(get_llm_client),
) -> ChatService:
    """FastAPI dependency returning the configured Phase 3 ChatService."""
    return build_chat_service(memory_manager, llm_client, settings=settings)


def get_voice_settings() -> Settings:
    """FastAPI dependency returning Settings for Phase 4 voice endpoints."""
    return get_settings()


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
    settings: Settings = Depends(get_voice_settings),
) -> BaseVoiceChatResponder:
    """FastAPI dependency returning the configured voice responder ('placeholder' or 'phase3')."""
    mode = (settings.voice_chat_responder or "placeholder").strip().lower()
    if mode == "placeholder":
        return PlaceholderPhase3Responder()
    if mode == "phase3":
        memory_manager = get_memory_manager()
        personality = load_personality_config(settings.personality_config_path)
        llm_client = create_llm_client(settings, personality=personality)
        chat_service = build_chat_service(memory_manager, llm_client, settings=settings)
        return Phase3VoiceChatResponder(chat_service)
    raise LLMConfigurationError(
        f"Unsupported VOICE_CHAT_RESPONDER {settings.voice_chat_responder!r}; expected 'placeholder' or 'phase3'."
    )
