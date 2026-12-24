"""FastAPI dependency providers for Mother AI."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.memory.memory_manager import MemoryManager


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
