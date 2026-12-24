"""Replaceable voice chat responder interface and Phase 3 placeholder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.ingestion.text_processor import detect_language


class VoiceChatReply(BaseModel):
    """Reply returned by the voice conversation responder before TTS synthesis."""

    reply_text: str
    language: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    responder_mode: str = "phase3_placeholder"
    memory_type: Literal["generated"] = "generated"
    ai_generated: Literal[True] = True
    ai_generated_label: Literal["AI-generated"] = "AI-generated"


class BaseVoiceChatResponder(ABC):
    """Abstract interface allowing Phase 3 RAG/LLM to replace the Phase 4 placeholder."""

    @abstractmethod
    def respond(self, transcript: str, detected_language: str) -> VoiceChatReply:
        """Produce a reply and provenance list for a transcribed user utterance."""


class PlaceholderPhase3Responder(BaseVoiceChatResponder):
    """Warm multilingual placeholder used while Phase 3 RAG + LLM is on hold."""

    def respond(self, transcript: str, detected_language: str) -> VoiceChatReply:
        lang = (detected_language or "").strip().lower()
        if lang not in {"ta", "en", "ta-en"}:
            inferred = detect_language(transcript or "")
            lang = inferred if inferred in {"ta", "en", "ta-en"} else "ta-en"

        if lang == "ta":
            reply_text = (
                "உங்கள் குரல் செய்தியைக் கேட்டேன். "
                "நினைவகத் தேடல் மற்றும் LLM பதில் பகுதி (Phase 3) தற்போது நிறுத்தி வைக்கப்பட்டுள்ளது; "
                "விரைவில் முழு நினைவக பதிலும் இணைக்கப்படும்."
            )
        elif lang == "en":
            reply_text = (
                "I heard your message clearly. "
                "Memory retrieval and LLM response generation (Phase 3) are currently on hold, "
                "so this is a placeholder voice reply without personal memory lookup."
            )
        else:
            reply_text = (
                "உங்கள் voice message கேட்டேன். "
                "Memory retrieval and LLM core (Phase 3) currently on hold-ல இருக்கு, "
                "so இது placeholder voice reply."
            )

        return VoiceChatReply(
            reply_text=reply_text,
            language=lang,
            sources=[],
            responder_mode="phase3_placeholder",
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
        )
