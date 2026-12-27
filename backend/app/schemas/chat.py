"""Pydantic v2 data contracts for Phase 3 LLM & personality chat endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.personas import DEFAULT_PERSONA_ID, normalize_persona_id
from app.schemas.memory import MemoryType, SearchFilters, normalize_memory_type

ChatLanguage = Literal["auto", "ta", "en", "ta-en"]


class ChatSource(BaseModel):
    """Exact original memory source backing a Phase 3 chat response."""

    model_config = ConfigDict(extra="ignore")

    conversation_id: str
    segment_id: str
    segment_ids: list[str] = Field(default_factory=list)
    start_time: float | None = None
    end_time: float | None = None
    date: str | None = None
    time: str | None = None
    timestamp_label: str | None = None
    speaker: str | None = None
    snippet: str
    memory_type: MemoryType = MemoryType.VERIFIED
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = 0.0
    source_verified: bool = False

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType) -> MemoryType:
        return normalize_memory_type(value)


class ChatRequest(BaseModel):
    """Request payload for `POST /api/v1/chat`."""

    model_config = ConfigDict(extra="ignore")

    message: str = Field(..., min_length=1, max_length=4000)
    persona_id: str = DEFAULT_PERSONA_ID
    session_id: str | None = Field(default=None, max_length=128)
    language: ChatLanguage = "auto"
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_rag: bool = True
    verified_only: bool = False
    filters: SearchFilters | None = None
    include_observations: bool = True

    @field_validator("message")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field 'message' must not be empty or whitespace-only.")
        return cleaned

    @field_validator("persona_id")
    @classmethod
    def _normalize_persona(cls, value: str) -> str:
        return normalize_persona_id(value)

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatResponse(BaseModel):
    """Response payload for `POST /api/v1/chat`."""

    chat_id: str
    persona_id: str = DEFAULT_PERSONA_ID
    session_id: str
    message: str
    reply: str
    detected_language: str
    used_rag: bool
    grounded: bool
    abstained: bool
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[ChatSource] = Field(default_factory=list)
    validation_flags: list[str] = Field(default_factory=list)
    provider: str
    model: str
    latency_ms: float = 0.0
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"
    created_at: str


class ChatSourcesResponse(BaseModel):
    """Response payload for `GET /api/v1/chat/{chat_id}/sources`."""

    chat_id: str
    persona_id: str = DEFAULT_PERSONA_ID
    session_id: str
    reply: str
    detected_language: str
    used_rag: bool
    grounded: bool
    abstained: bool
    sources: list[ChatSource] = Field(default_factory=list)
    validation_flags: list[str] = Field(default_factory=list)
    provider: str
    model: str
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"
    created_at: str


class ChatHistoryRecord(BaseModel):
    """MongoDB `chat_history` collection contract (always AI-generated)."""

    model_config = ConfigDict(extra="ignore")

    chat_id: str
    persona_id: str = DEFAULT_PERSONA_ID
    session_id: str
    user_message: str
    assistant_reply: str
    detected_language: str
    used_rag: bool = True
    grounded: bool = True
    abstained: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    sources: list[ChatSource] = Field(default_factory=list)
    validation_flags: list[str] = Field(default_factory=list)
    provider: str = "local_fallback"
    model: str = "extractive-grounded-v1"
    latency_ms: float = 0.0
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"
    created_at: str
