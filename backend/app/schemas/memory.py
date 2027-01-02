"""Pydantic v2 data contracts for Mother AI conversational memory & hybrid RAG."""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MemoryType(str, Enum):
    """Confidence and provenance classification for conversational memories."""

    VERIFIED = "verified"
    DERIVED = "derived"
    UNCERTAIN = "uncertain"
    GENERATED = "generated"


def normalize_memory_type(value: str | MemoryType) -> MemoryType:
    """Normalize a memory_type value, mapping legacy 'recorded' to VERIFIED."""
    if isinstance(value, MemoryType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid memory_type: {value!r}")

    normalized = value.strip().lower()
    if normalized == "recorded":
        return MemoryType.VERIFIED
    try:
        return MemoryType(normalized)
    except ValueError as exc:
        raise ValueError(f"Unknown memory_type: {value!r}") from exc


def _normalize_optional_memory_type(value: str | MemoryType | None) -> MemoryType | None:
    if value is None:
        return None
    return normalize_memory_type(value)


class ConversationRecord(BaseModel):
    """MongoDB `conversations` collection contract."""

    model_config = ConfigDict(extra="ignore")

    conversation_id: str
    source_file: str = ""
    source_type: str = "unknown"
    language: str = "unknown"
    date: str | None = None
    speakers: list[str] = Field(default_factory=list)
    message_count: int = 0
    verified: bool = False
    memory_type: MemoryType | None = None
    topic: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType | None) -> MemoryType | None:
        return _normalize_optional_memory_type(value)


class SegmentRecord(BaseModel):
    """MongoDB `segments` collection contract (audio or WhatsApp turn)."""

    model_config = ConfigDict(extra="ignore")

    segment_id: str
    conversation_id: str
    turn_index: int | None = None
    source_file: str | None = None
    source_type: str | None = None
    speaker: str
    start: float | None = None
    end: float | None = None
    date: str | None = None
    time: str | None = None
    text_original: str
    text_normalized: str | None = None
    translation_en: str | None = None
    language: str = "unknown"
    verified: bool = False
    memory_type: MemoryType | None = None
    overlapping: bool = False

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType | None) -> MemoryType | None:
        return _normalize_optional_memory_type(value)

    @model_validator(mode="after")
    def _validate_time_bounds(self) -> SegmentRecord:
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(
                f"Segment {self.segment_id}: end ({self.end}) must be > start ({self.start})"
            )
        return self


class MemoryRecord(BaseModel):
    """MongoDB `memories` collection contract."""

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    category: str
    description: str
    people: list[str] = Field(default_factory=list)
    source_conversation: str | None = None
    source_segments: list[str] = Field(default_factory=list)
    memory_type: MemoryType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    language: str = "unknown"
    date: str | None = None

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType) -> MemoryType:
        return normalize_memory_type(value)


class PersonalityObservationRecord(BaseModel):
    """MongoDB `personality_observations` collection contract."""

    model_config = ConfigDict(extra="ignore")

    observation_id: str
    pattern: str
    category: str = "communication"
    description: str | None = None
    evidence_conversations: list[str] = Field(default_factory=list)
    evidence_segments: list[str] = Field(default_factory=list)
    language: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ConversationChunk(BaseModel):
    """3-8 turn conversational window indexed into Qdrant."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    conversation_id: str
    segment_ids: list[str]
    speakers: list[str]
    language: str = "unknown"
    topic: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    date: str | None = None
    time: str | None = None
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    mother_turns: int = 0
    turn_count: int = 0
    source_verified: bool = False
    source_type: str = "unknown"
    memory_type: MemoryType = MemoryType.VERIFIED
    text: str

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType) -> MemoryType:
        return normalize_memory_type(value)


class SparseEmbedding(BaseModel):
    """Sorted, unique-index sparse lexical vector for Qdrant."""

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_sparse_vector(self) -> SparseEmbedding:
        if len(self.indices) != len(self.values):
            raise ValueError(
                f"SparseEmbedding length mismatch: {len(self.indices)} indices vs {len(self.values)} values"
            )
        prev_idx = -1
        for idx, val in zip(self.indices, self.values):
            if idx < 0:
                raise ValueError(f"SparseEmbedding index must be non-negative, got {idx}")
            if idx <= prev_idx:
                raise ValueError(
                    "SparseEmbedding indices must be strictly increasing and unique"
                )
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(
                    f"SparseEmbedding values must be positive finite floats, got {val}"
                )
            prev_idx = idx
        return self


class SearchFilters(BaseModel):
    """Optional metadata filters for hybrid memory search."""

    language: str | None = None
    speaker: str | None = None
    memory_type: MemoryType | None = None
    verified_only: bool = False
    conversation_id: str | None = None
    source_type: str | None = None

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType | None) -> MemoryType | None:
        return _normalize_optional_memory_type(value)


class TurnRecord(BaseModel):
    """Verified or recorded conversation turn fetched from MongoDB."""

    model_config = ConfigDict(extra="ignore")

    segment_id: str
    conversation_id: str
    speaker: str
    text_original: str
    text_normalized: str | None = None
    translation_en: str | None = None
    language: str = "unknown"
    start: float | None = None
    end: float | None = None
    date: str | None = None
    time: str | None = None
    verified: bool = False


class MemoryCitation(BaseModel):
    """Exact source citation pointing to conversation and segment/timestamp."""

    conversation_id: str
    segment_id: str
    segment_ids: list[str] = Field(default_factory=list)
    start_time: float | None = None
    end_time: float | None = None
    date: str | None = None
    time: str | None = None
    timestamp_label: str | None = None


class MemorySearchResult(BaseModel):
    """Single retrieved memory evidence item with citation and source turns."""

    chunk_id: str
    conversation_id: str
    segment_id: str
    segment_ids: list[str] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    language: str = "unknown"
    memory_type: MemoryType
    confidence: float = Field(ge=0.0, le=1.0)
    score: float
    source_verified: bool = False
    start_time: float | None = None
    end_time: float | None = None
    date: str | None = None
    time: str | None = None
    timestamp_label: str | None = None
    citation: MemoryCitation
    text: str
    turns: list[TurnRecord] = Field(default_factory=list)

    @field_validator("memory_type", mode="before")
    @classmethod
    def _validate_memory_type(cls, value: str | MemoryType) -> MemoryType:
        return normalize_memory_type(value)


class MemorySearchResponse(BaseModel):
    """API response schema for `GET /api/v1/memories/search`."""

    query: str
    normalized_query: str
    detected_language: str
    mode: Literal["hybrid", "dense", "sparse", "keyword"]
    total: int
    results: list[MemorySearchResult] = Field(default_factory=list)
    # Tamil-script text that was searched when the query was Tanglish
    converted_query: str | None = None
    # False when even the best result is too weak to be evidence
    relevant: bool = True


class ConversationSummary(BaseModel):
    """Summary metadata for a stored conversation."""

    model_config = ConfigDict(extra="ignore")

    conversation_id: str
    source_file: str = ""
    source_type: str = "unknown"
    language: str = "unknown"
    date: str | None = None
    speakers: list[str] = Field(default_factory=list)
    message_count: int = 0
    verified: bool = False
    topic: str | None = None


class ConversationListResponse(BaseModel):
    """Paginated response schema for `GET /api/v1/conversations`."""

    items: list[ConversationSummary] = Field(default_factory=list)
    total: int = 0
    limit: int = 20
    offset: int = 0


class ConversationDetailResponse(BaseModel):
    """Detailed conversation view with ordered turns."""

    conversation: ConversationSummary
    turns: list[TurnRecord] = Field(default_factory=list)
