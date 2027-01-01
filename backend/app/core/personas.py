"""Persona registry: which database, collection, personality, and voice belong to whom."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from app.core.config import Settings, get_settings

DEFAULT_PERSONA_ID = "mother"
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Personas must never share one of these, or one person's data would surface as the other's.
_EXCLUSIVE_FIELDS = (
    "mongodb_db_name",
    "qdrant_collection",
    "curated_dir",
    "voice_output_dir",
    "voice_reference_dir",
)
# Single-persona settings (.env) that predate the registry. They keep working for `mother` only.
_LEGACY_SETTINGS = (
    "mongodb_db_name",
    "qdrant_collection",
    "curated_dir",
    "voice_output_dir",
    "personality_config_path",
)


class UnknownPersonaError(LookupError):
    """The requested persona_id is not in the registry."""


def normalize_persona_id(value: str) -> str:
    return value.strip().lower()


class PersonaPrompt(BaseModel):
    """Example question shown on the empty chat screen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    language: Literal["en", "ta", "ta-en"]
    text: str = Field(min_length=1)


class PersonaConfig(BaseModel):
    """One persona and the resources that belong only to it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    persona_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    display_name: str = Field(min_length=1)
    subtitle: str = ""
    primary_speaker: str = Field(min_length=1)
    counterpart_speaker: str = Field(min_length=1)
    mongodb_db_name: str = Field(min_length=1)
    qdrant_collection: str = Field(min_length=1)
    personality_config_path: Path
    curated_dir: Path
    voice_output_dir: Path
    voice_reference_dir: Path
    example_prompts: tuple[PersonaPrompt, ...] = ()

    @field_validator(
        "personality_config_path", "curated_dir", "voice_output_dir", "voice_reference_dir"
    )
    @classmethod
    def _from_repo_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else _REPO_ROOT / value

    @model_validator(mode="after")
    def _speakers_differ(self) -> PersonaConfig:
        if self.primary_speaker == self.counterpart_speaker:
            raise ValueError(f"Persona '{self.persona_id}' uses one label for both speakers.")
        return self

    def reference_clip(self) -> Path | None:
        """The first exported reference clip of this persona's own voice, if there is one."""
        if not self.voice_reference_dir.is_dir():
            return None
        return min(self.voice_reference_dir.glob(f"{self.primary_speaker}_ref_*.wav"), default=None)

    def named_reference_clip(self, name: str) -> Path:
        """The path of a chosen clip, which must be one of this persona's own."""
        stem = name.strip().removesuffix(".wav")
        if not re.fullmatch(rf"{re.escape(self.primary_speaker)}_ref_[\w-]+", stem):
            raise ValueError(
                f"VOICE_REFERENCE_CLIPS for '{self.persona_id}' must be a clip name like "
                f"'{self.primary_speaker}_ref_01', not {name!r}."
            )
        return self.voice_reference_dir / f"{stem}.wav"


class PersonaRegistry:
    """Validated personas, looked up by id."""

    def __init__(self, personas: list[PersonaConfig]) -> None:
        self._personas = {persona.persona_id: persona for persona in personas}
        for field in _EXCLUSIVE_FIELDS:
            owners: dict[Any, str] = {}
            for persona in personas:
                value = getattr(persona, field)
                if value in owners:
                    raise ValueError(
                        f"Personas '{owners[value]}' and '{persona.persona_id}' share {field}={value}."
                    )
                owners[value] = persona.persona_id

    def __iter__(self) -> Iterator[PersonaConfig]:
        return iter(self._personas.values())

    def get(self, persona_id: str) -> PersonaConfig:
        persona = self._personas.get(normalize_persona_id(persona_id))
        if persona is None:
            raise UnknownPersonaError(
                f"Unknown persona_id {persona_id!r}; expected one of: {', '.join(self._personas)}."
            )
        return persona


@lru_cache
def _load_registry(path: Path) -> PersonaRegistry:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = data.get("personas") if isinstance(data, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Persona registry {path} must contain a non-empty 'personas' mapping.")
    return PersonaRegistry(
        [PersonaConfig.model_validate({**entry, "persona_id": key}) for key, entry in entries.items()]
    )


def get_persona_registry(settings: Settings | None = None) -> PersonaRegistry:
    path = (settings or get_settings()).personas_config_path
    # The configured default is repo-relative; the server may start in another folder.
    return _load_registry(path if path.is_absolute() else _REPO_ROOT / path)


def settings_for_persona(settings: Settings, persona: PersonaConfig) -> Settings:
    """Return a copy of the settings that points only at this persona's data."""
    scoped: dict[str, Any] = {field: getattr(persona, field) for field in _LEGACY_SETTINGS}
    if persona.persona_id == DEFAULT_PERSONA_ID:
        for field in _LEGACY_SETTINGS:
            value = getattr(settings, field)
            if value != Settings.model_fields[field].default:
                scoped[field] = value
        for other in get_persona_registry(settings):
            for field in _EXCLUSIVE_FIELDS:
                if other.persona_id != persona.persona_id and scoped.get(field) == getattr(other, field):
                    raise ValueError(
                        f"The {field.upper()} setting points '{persona.persona_id}' at the "
                        f"{field} of '{other.persona_id}'."
                    )

    registry = get_persona_registry(settings)
    chosen_clips = {
        registry.get(persona_id).persona_id: name
        for persona_id, name in settings.voice_reference_clips.items()
    }
    if persona.persona_id in chosen_clips:
        # A missing file is not replaced by another clip: the voice endpoints report it.
        reference = persona.named_reference_clip(chosen_clips[persona.persona_id])
    elif persona.persona_id == DEFAULT_PERSONA_ID and settings.voice_default_reference_audio:
        reference = settings.voice_default_reference_audio
    else:
        reference = persona.reference_clip()
    scoped["voice_default_reference_audio"] = reference
    return settings.model_copy(update=scoped)
