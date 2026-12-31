"""Version-controlled personality configuration loader and language helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field
import yaml

from app.ingestion.text_processor import detect_language

DEFAULT_PERSONALITY_PATH = Path(__file__).resolve().parent / "personality.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[3]
SUPPORTED_RESPONSE_LANGUAGES = {"ta", "en", "ta-en"}


class LanguageRuleConfig(BaseModel):
    """Language-specific response instructions."""

    model_config = ConfigDict(extra="ignore")

    description: str
    instruction: str


class StyleConfig(BaseModel):
    """Baseline conversational style constraints (no invented psychology)."""

    model_config = ConfigDict(extra="ignore")

    tone: str = "warm, grounded, respectful, calm"
    verbosity: str = "concise (2-4 sentences unless asked for detail)"
    preserve_original_quotes: bool = True
    avoid_robotic_literal_translation: bool = True
    baseline_note: str = ""
    # "recall" reports what was said, with citations; "companion" talks to the user in the
    # persona's own way of speaking and keeps the citations in `sources` only.
    conversation_mode: Literal["recall", "companion"] = "recall"
    speaks_as: str = ""  # companion mode: whose voice, and to whom
    speech_habits: list[str] = Field(default_factory=list)  # companion mode: how they talk
    temperature: float | None = None  # companion mode: overrides LLM_TEMPERATURE


class MemoryRulesConfig(BaseModel):
    """Strict grounding and provenance rules."""

    model_config = ConfigDict(extra="ignore")

    use_verified_memories: bool = True
    cite_original_sources: bool = True
    invent_personal_history: bool = False
    never_index_generated_as_factual: bool = True
    prefer_honest_uncertainty: bool = True


class DisclosureRulesConfig(BaseModel):
    """Transparency and non-consciousness rules."""

    model_config = ConfigDict(extra="ignore")

    disclose_ai_identity: bool = True
    do_not_claim_consciousness: bool = True
    ai_label: str = "AI-generated"


class LocalizedMessagesConfig(BaseModel):
    """Localized fallback/disclosure templates for ta, en, and ta-en."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    en: str
    ta: str
    ta_en: str = Field(alias="ta-en")

    def for_language(self, language: str) -> str:
        norm = (language or "").strip().lower()
        if norm == "ta":
            return self.ta
        if norm == "en":
            return self.en
        return self.ta_en


class PersonalityConfig(BaseModel):
    """Validated representation of `personality.yaml`."""

    model_config = ConfigDict(extra="ignore")

    version: str = "1.0"
    role_label: str = "Mother AI (conversational memory assistant)"
    supported_languages: list[str] = Field(
        default_factory=lambda: ["tamil", "english", "tamil_english_mixed"]
    )
    language_rules: dict[str, LanguageRuleConfig] = Field(default_factory=dict)
    style: StyleConfig = Field(default_factory=StyleConfig)
    memory_rules: MemoryRulesConfig = Field(default_factory=MemoryRulesConfig)
    disclosure_rules: DisclosureRulesConfig = Field(default_factory=DisclosureRulesConfig)
    abstention_messages: LocalizedMessagesConfig = Field(
        default_factory=lambda: LocalizedMessagesConfig.model_validate(
            {
                "en": "I could not find a recorded conversation about that.",
                "ta": "அதைப் பற்றிய பதிவு செய்யப்பட்ட உரையாடலை என்னால் கண்டுபிடிக்க முடியவில்லை.",
                "ta-en": "அதைப் பற்றிய recorded conversation எனக்கு கிடைக்கவில்லை.",
            }
        )
    )
    ai_identity_notices: LocalizedMessagesConfig = Field(
        default_factory=lambda: LocalizedMessagesConfig.model_validate(
            {
                "en": "I am an AI-generated conversational memory assistant, not a conscious person.",
                "ta": "நான் AI நினைவக உதவியாளர்; உணர்வுள்ள மனிதர் அல்ல.",
                "ta-en": "நான் AI memory assistant; conscious human அல்ல.",
            }
        )
    )


def load_personality_config(
    path: Path | str | None = None, *, user_name: str = "", user_name_tamil: str = ""
) -> PersonalityConfig:
    """Load and validate `personality.yaml` safely.

    `user_name` and `user_name_tamil` fill `{user_name}` and `{user_name_tamil}` in speech
    habits. If only one is set it fills both; if neither is, those habits are dropped.
    """
    target = Path(path) if path is not None else DEFAULT_PERSONALITY_PATH
    if not target.is_absolute() and not target.is_file():
        # The configured default is repo-relative; the server may start in another folder.
        target = _REPO_ROOT / target
    if not target.is_file():
        if path is not None:
            raise FileNotFoundError(f"Personality config file not found: {target}")
        return PersonalityConfig()

    raw_text = target.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, Mapping):
        raise ValueError(f"Personality config at {target} must be a YAML mapping.")
    config = PersonalityConfig.model_validate(dict(data))
    name = user_name.strip() or user_name_tamil.strip()
    tamil_name = user_name_tamil.strip() or name
    config.style.speech_habits = [
        habit.replace("{user_name}", name).replace("{user_name_tamil}", tamil_name)
        for habit in config.style.speech_habits
        if name or "{user_name" not in habit
    ]
    return config


def resolve_response_language(text: str, hint: str = "auto") -> str:
    """Resolve response language ('ta', 'en', or 'ta-en') from hint or input text."""
    norm_hint = (hint or "auto").strip().lower()
    if norm_hint in SUPPORTED_RESPONSE_LANGUAGES:
        return norm_hint

    detected = detect_language(text or "")
    if detected in SUPPORTED_RESPONSE_LANGUAGES:
        return detected
    return "en"


_IDENTITY_QUESTION_PATTERNS = (
    re.compile(
        r"\bare\s+you\s+(?:really\s+|actually\s+)?(?:an?\s+)?(?:real\s+)?"
        r"(?:human|person|conscious|alive|sentient|ai|real|bot|machine)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bare\s+you\s+(?:really\s+|actually\s+)?my\s+(?:real\s+)?"
        r"(?:mother|mom|mum|amma|sister|sis|akka|thangachi|thangai)\b",
        re.IGNORECASE,
    ),
    # Only the bare question: "Who are you going with?" is an ordinary memory query.
    re.compile(
        r"\bwho\s+are\s+you(?:\s+(?:really|exactly|actually))?\s*(?:[?!.,]|$)", re.IGNORECASE
    ),
    re.compile(r"\bdo\s+you\s+have\s+(?:real\s+)?(?:feelings|consciousness|a\s+soul)\b", re.IGNORECASE),
    # The Tamil/Tanglish patterns need the question ending, so "நீங்க airport-க்கு போனீங்களா?"
    # or "நீங்க உண்மையான காரணம் சொல்லுங்க" are not mistaken for identity questions.
    re.compile(r"(?:நீங்கள்|நீங்க|நீ)\s+(?:ஒரு\s+)?(?:உண்மையான\s+)?மனித(?:ரா|னா)"),
    re.compile(
        r"(?:நீங்கள்|நீங்க|நீ)\s+(?:ஒரு\s+)?(?:ai\s*-?\s*(?:யா|ஆ|தானா|\?|$)|real\s*-?\s*ஆ\s*(?:\?|$))",
        re.IGNORECASE,
    ),
    re.compile(r"conscious\s+human", re.IGNORECASE),
)


def is_identity_question(text: str) -> bool:
    """Detect direct questions asking whether the assistant is human, real, or conscious."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(pattern.search(cleaned) for pattern in _IDENTITY_QUESTION_PATTERNS)


def format_personality_block(
    config: PersonalityConfig,
    language: str,
    observations: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render the personality configuration block for `prompt_builder.py`."""
    norm_lang = language if language in SUPPORTED_RESPONSE_LANGUAGES else "ta-en"
    lang_rule = config.language_rules.get(norm_lang)

    lines = [
        f"Role: {config.role_label}",
        f"Target language: {norm_lang}"
        + (f" ({lang_rule.description})" if lang_rule else ""),
        f"Tone: {config.style.tone}",
        f"Verbosity: {config.style.verbosity}",
    ]
    if lang_rule is not None:
        lines.append(f"Language instruction: {lang_rule.instruction}")
    if config.style.preserve_original_quotes:
        lines.append("Preserve original Tamil/English phrasing verbatim when quoting evidence.")
    if config.style.avoid_robotic_literal_translation:
        lines.append("Avoid stiff literal translation; keep code-switching natural.")

    lines.append(
        "Rules: "
        f"use_verified_memories={config.memory_rules.use_verified_memories}, "
        f"cite_original_sources={config.memory_rules.cite_original_sources}, "
        f"invent_personal_history={config.memory_rules.invent_personal_history}, "
        f"disclose_ai_identity={config.disclosure_rules.disclose_ai_identity}, "
        f"do_not_claim_consciousness={config.disclosure_rules.do_not_claim_consciousness}."
    )

    clean_obs: list[str] = []
    for obs in observations:
        pattern = str(obs.get("pattern") or "").strip()
        if not pattern:
            continue
        ev_convs = [str(cid) for cid in (obs.get("evidence_conversations") or []) if cid]
        ev_label = f" [evidence: {', '.join(ev_convs[:3])}]" if ev_convs else ""
        clean_obs.append(f"- {pattern}{ev_label}")

    if clean_obs:
        lines.append("Observed communication patterns (evidence-backed):")
        lines.extend(clean_obs[:10])

    return "\n".join(lines)
