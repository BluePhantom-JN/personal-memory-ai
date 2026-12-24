"""FastAPI dependency providers for Mother AI."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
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


def get_voice_chat_responder() -> BaseVoiceChatResponder:
    """FastAPI dependency returning the replaceable Phase 4 chat responder."""
    return PlaceholderPhase3Responder()
