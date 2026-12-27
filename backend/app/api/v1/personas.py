"""Persona listing for the UI switcher."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.deps import get_voice_settings
from app.core.config import Settings
from app.core.personas import PersonaPrompt, get_persona_registry, settings_for_persona

router = APIRouter(prefix="/personas", tags=["personas"])


class PersonaSummary(BaseModel):
    """Display data only: no paths, database names, or collection names."""

    persona_id: str
    display_name: str
    subtitle: str
    primary_speaker: str
    example_prompts: list[PersonaPrompt]
    is_default: bool
    has_reference_voice: bool


@router.get("", response_model=list[PersonaSummary])
def list_personas(settings: Settings = Depends(get_voice_settings)) -> list[PersonaSummary]:
    """List the personas that can be chatted with."""
    summaries = []
    for persona in get_persona_registry(settings):
        reference = settings_for_persona(settings, persona).voice_default_reference_audio
        summaries.append(
            PersonaSummary(
                persona_id=persona.persona_id,
                display_name=persona.display_name,
                subtitle=persona.subtitle,
                primary_speaker=persona.primary_speaker,
                example_prompts=list(persona.example_prompts),
                is_default=persona.persona_id == settings.default_persona_id,
                has_reference_voice=reference is not None and reference.is_file(),
            )
        )
    return summaries
