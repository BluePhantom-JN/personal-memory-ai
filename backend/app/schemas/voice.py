"""Pydantic v2 data contracts for Mother AI Phase 4 voice intelligence."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.personas import DEFAULT_PERSONA_ID

VoiceLanguage = Literal["auto", "ta", "en", "ta-en"]
DetectedVoiceLanguage = Literal["ta", "en", "ta-en", "unknown"]


class VoiceSynthesizeRequest(BaseModel):
    """Input payload for `POST /api/v1/voice/synthesize`."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(..., min_length=1, max_length=2000)
    persona_id: str = DEFAULT_PERSONA_ID
    language: VoiceLanguage = "auto"
    reference_audio_path: str | None = None
    reference_text: str | None = Field(default=None, max_length=1000)
    response_format: Literal["json", "wav"] = "json"
    backend: str | None = None

    @field_validator("text")
    @classmethod
    def _validate_non_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace-only")
        if len(cleaned) > 2000:
            raise ValueError("text must be at most 2000 characters")
        return cleaned

    @field_validator("reference_audio_path", "reference_text", "backend", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value


class VoiceSynthesizeResponse(BaseModel):
    """JSON response for `POST /api/v1/voice/synthesize`."""

    persona_id: str = DEFAULT_PERSONA_ID
    audio_id: str
    synthesized_audio_url: str
    audio_base64: str
    audio_format: Literal["wav"] = "wav"
    sample_rate: int
    channels: int = 1
    duration_sec: float
    language: str
    reference_used: bool
    backend: str
    model_name: str
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"


class VoiceChatResponse(BaseModel):
    """Response payload for `POST /api/v1/chat/voice`."""

    persona_id: str = DEFAULT_PERSONA_ID
    transcript: str
    detected_language: str
    asr_backend: str
    asr_confidence: float = Field(..., ge=0.0, le=1.0)
    ai_text: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    responder_mode: str = "phase3_placeholder"
    audio_id: str
    synthesized_audio_url: str
    audio_base64: str
    audio_format: Literal["wav"] = "wav"
    sample_rate: int
    duration_sec: float
    tts_backend: str
    tts_model: str
    reference_used: bool
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"


class BenchmarkSentence(BaseModel):
    """Fixed benchmark sentence entry for multilingual TTS evaluation."""

    sentence_id: str
    language: Literal["ta", "en", "ta-en"]
    category: Literal["everyday", "question", "long"]
    text: str
    notes: str = ""


class VoiceEvaluationRubricScores(BaseModel):
    """Human or judge 1.0–5.0 rubric ratings for synthesized voice quality."""

    model_config = ConfigDict(extra="ignore")

    pronunciation_accuracy: float | None = Field(default=None, ge=1.0, le=5.0)
    voice_similarity: float | None = Field(default=None, ge=1.0, le=5.0)
    naturalness: float | None = Field(default=None, ge=1.0, le=5.0)
    rhythm: float | None = Field(default=None, ge=1.0, le=5.0)
    code_switching: float | None = Field(default=None, ge=1.0, le=5.0)
    audio_artifacts: float | None = Field(default=None, ge=1.0, le=5.0)
