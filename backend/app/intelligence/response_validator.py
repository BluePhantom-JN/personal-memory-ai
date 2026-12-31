"""Response validator enforcing citations, abstention, and AI-disclosure safeguards."""

from __future__ import annotations

import re
from typing import Sequence

from pydantic import BaseModel, Field

from app.intelligence.personality import PersonalityConfig
from app.schemas.chat import ChatSource
from app.schemas.memory import MemorySearchResult, MemoryType

# Record IDs: `conv_0001`, `batch_conv_0001_seg_0002` (Kaggle batch), `wa_0001_msg_0003`, ...
_ENTITY_ID = r"\b(?:batch_)?(?:conv|wa|mem|seg)[_-][A-Za-z0-9_-]+"
_ENTITY_ID_RE = re.compile(_ENTITY_ID, re.IGNORECASE)
# Either a whole bracketed span or a bare record ID outside brackets
_CITATION_TOKEN_RE = re.compile(rf"\[(?P<inner>[^\[\]]*)\]|(?P<bare>{_ENTITY_ID})", re.IGNORECASE)
_ID_LABEL_RE = re.compile(r"^(?:conversation|segment)(?:_id)?\s*[:=]\s*", re.IGNORECASE)
_HISTORY_TAG_RE = re.compile(r"^\s*(?:\[AI-generated prior turn\]\s*)+", re.IGNORECASE)
_QUOTED_SPAN_RE = re.compile(r"[\"“]([^\"“”]+)[\"”]")

# Consciousness / human-identity claims blocked when do_not_claim_consciousness is True
_I_AM = r"\bi(?:\s+am|['’]m)\s+(?:really\s+|actually\s+)?"
_TA_NOT_NEGATED = r"(?![^.,!?;\n]*(?:அல்ல|இல்ல|கிடையாது))"
_CONSCIOUSNESS_PATTERNS = (
    re.compile(
        _I_AM + r"(?:a\s+)?(?:real\s+|living\s+)?"
        r"(?:human(?![- ]like)|person|alive|sentient|conscious(?!\s+(?:of|that|about)\b))\b",
        re.I,
    ),
    re.compile(r"\bi\s+have\s+(?:real\s+)?(?:feelings|a\s+soul|consciousness)\b", re.I),
    re.compile(
        _I_AM + r"your\s+(?:real\s+|actual\s+)?"
        r"(?:mother|mom|mum|amma|sister|sis|akka|thangachi|thangai)\b(?!\s*(?:AI\b|['’]s))",
        re.I,
    ),
    re.compile(
        r"நான்\s+(?:ஒரு\s+)?(?:உண்மையான\s+)?(?:மனிதன்|மனிதி|மனிதர்|உயிருள்ள|உணர்வுள்ள)"
        + _TA_NOT_NEGATED
    ),
    re.compile(r"நான்\s+(?:தான்\s+)?(?:உங்கள்|உங்க|உன்)\s+(?:உண்மையான\s+)?"
        r"(?:அம்மா|அக்கா|தங்கச்சி|தங்கை|சகோதரி)\s*(?:தான்|[.,!]|$)"
    ),
    re.compile(r"எனக்கு\s+(?:உண்மையான\s+)?உணர்வுகள்\s+உள்ளன"),
)

# The model's own "I found nothing" replies (prompt rule 4), which must not carry sources
_ABSTENTION_PATTERNS = (
    re.compile(
        r"\b(?:could\s+not|couldn['’]t|cannot|can\s+not|can['’]t|did\s+not|didn['’]t|"
        r"do\s+not|don['’]t)\s+(?:find|have|see|locate|verify)\s+"
        r"(?:(?:a|any|the|that)\s+)?(?:\w+\s+){0,2}(?:conversations?|memory|memories|records?|recordings?)\b",
        re.I,
    ),
    re.compile(r"\bno\s+(?:recorded|matching|relevant)\s+(?:conversations?|memory|memories)\b", re.I),
    re.compile(
        r"(?:உரையாடல|பதிவு|நினைவு|conversation|memory|memories)[^.!?\n]{0,60}"
        r"(?:கண்டுபிடிக்க\s+முடியவில்லை|கிடைக்கவில்லை|கிடைக்கல|சரிபார்க்க\s+முடியாது|"
        r"verify\s+பண்ண\s+முடியாது)",
        re.I,
    ),
)
_CONTRAST_RE = re.compile(r"\b(?:but|however|although)\b|ஆனால்|ஆனா(?![\u0B80-\u0BFF])", re.I)

# Ungrounded memory claims forbidden when RAG is disabled or no sources matched
_UNGROUNDED_MEMORY_CLAIM_PATTERNS = (
    re.compile(
        r"\b(?:in\s+our\s+recorded\s+(?:call|chat|conversation)|"
        r"as\s+we\s+discussed\s+on|"
        r"you\s+(?:told|asked|mentioned\s+to)\s+me\s+(?:on|in|last|yesterday)|"
        r"i\s+remember\s+when\s+we)\b",
        re.I,
    ),
    re.compile(r"நம்ம\s+(?:போன்ல|call-?ல)\s+பேசினப்ப"),
    re.compile(r"பதிவு\s+செய்யப்பட்ட\s+உரையாடலில்\s+நீங்கள்\s+சொன்ன"),
)


class ValidationResult(BaseModel):
    """Validated Phase 3 response with exact provenance and safety flags."""

    reply: str
    grounded: bool
    abstained: bool
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[ChatSource] = Field(default_factory=list)
    validation_flags: list[str] = Field(default_factory=list)


def _truncate_snippet(text: str, max_chars: int) -> str:
    cleaned = (text or "").strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def extract_chat_sources(
    results: Sequence[MemorySearchResult],
    *,
    max_snippet_chars: int = 320,
) -> list[ChatSource]:
    """Convert non-generated Phase 2 MemorySearchResult items into exact ChatSource records."""
    sources: list[ChatSource] = []
    seen: set[tuple[str, str]] = set()

    for item in results:
        if item.memory_type == MemoryType.GENERATED:
            continue

        key = (item.citation.conversation_id, item.citation.segment_id)
        if key in seen:
            continue
        seen.add(key)

        speaker: str | None = None
        snippet_raw = item.text
        if item.turns:
            primary_turn = next(
                (t for t in item.turns if t.segment_id == item.citation.segment_id),
                item.turns[0],
            )
            speaker = primary_turn.speaker
            # Preserve exact text_original verbatim
            snippet_raw = primary_turn.text_original
        elif item.speakers:
            speaker = item.speakers[0]

        sources.append(
            ChatSource(
                conversation_id=item.citation.conversation_id,
                segment_id=item.citation.segment_id,
                segment_ids=list(item.citation.segment_ids or item.segment_ids),
                start_time=item.citation.start_time,
                end_time=item.citation.end_time,
                date=item.citation.date,
                time=item.citation.time,
                timestamp_label=item.citation.timestamp_label,
                speaker=speaker,
                snippet=_truncate_snippet(snippet_raw, max_snippet_chars),
                memory_type=item.memory_type,
                confidence=item.confidence,
                score=item.score,
                source_verified=item.source_verified,
            )
        )
    return sources


def _collect_allowed_ids(results: Sequence[MemorySearchResult]) -> set[str]:
    allowed: set[str] = set()
    for item in results:
        if item.conversation_id:
            allowed.add(item.conversation_id.lower())
        if item.citation.conversation_id:
            allowed.add(item.citation.conversation_id.lower())
        if item.segment_id:
            allowed.add(item.segment_id.lower())
        if item.citation.segment_id:
            allowed.add(item.citation.segment_id.lower())
        for sid in item.segment_ids:
            allowed.add(sid.lower())
        for sid in item.citation.segment_ids:
            allowed.add(sid.lower())
        for turn in item.turns:
            allowed.add(turn.conversation_id.lower())
            allowed.add(turn.segment_id.lower())
    return allowed


def _collect_allowed_pairs(results: Sequence[MemorySearchResult]) -> dict[str, set[str]]:
    """Map each retrieved conversation ID to the segment IDs that belong to it."""
    pairs: dict[str, set[str]] = {}
    for item in results:
        for conv_id in (item.conversation_id, item.citation.conversation_id):
            pairs.setdefault(conv_id.lower(), set()).update(
                sid.lower()
                for sid in (
                    item.segment_id,
                    item.citation.segment_id,
                    *item.segment_ids,
                    *item.citation.segment_ids,
                )
            )
        for turn in item.turns:
            pairs.setdefault(turn.conversation_id.lower(), set()).add(turn.segment_id.lower())
    return pairs


def _is_valid_piped_citation(
    inner: str, allowed_ids: set[str], pairs: dict[str, set[str]]
) -> bool:
    """Check `conv | seg | ...`, including several citations in one bracket.

    Models write `conv | seg_1, seg_2` and `conv | seg_1 | time, conv | seg_2 | time`;
    every segment must belong to the conversation it is listed under.
    """
    first, *fields = inner.split("|")
    conversation = _ID_LABEL_RE.sub("", first.strip()).lower()
    if conversation not in pairs:
        return False
    expect_segment = True
    for index, field in enumerate(fields):
        tokens = [
            _ID_LABEL_RE.sub("", token.strip()).lower() for token in re.split(r"[,;]", field)
        ]
        tokens = [token for token in tokens if token]
        # The last item before another "|" may start the next citation
        next_conversation = None
        has_more = index < len(fields) - 1
        if has_more and len(tokens) > 1 and tokens[-1] in pairs:
            next_conversation = tokens.pop()
        if expect_segment:
            if not tokens or any(token not in pairs[conversation] for token in tokens):
                return False
        elif any(eid.lower() not in allowed_ids for eid in _ENTITY_ID_RE.findall(field)):
            return False
        expect_segment = next_conversation is not None
        conversation = next_conversation or conversation
    return True


def _is_valid_citation(inner: str, allowed_ids: set[str], pairs: dict[str, set[str]]) -> bool:
    if "|" in inner:
        return _is_valid_piped_citation(inner, allowed_ids, pairs)
    if inner.strip().lower() in allowed_ids:
        return True
    return all(eid.lower() in allowed_ids for eid in _ENTITY_ID_RE.findall(inner))


def _strip_invalid_citations(
    text: str, allowed_ids: set[str], pairs: dict[str, set[str]]
) -> tuple[str, bool, bool]:
    """Remove citations outside the evidence; returns (text, stripped_any, kept_any)."""
    stripped = False
    kept = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal stripped, kept
        inner = match.group("inner")
        if inner is not None:
            is_citation = (
                "|" in inner
                or inner.strip().lower() in allowed_ids
                or _ENTITY_ID_RE.search(inner) is not None
            )
            if not is_citation:
                return match.group(0)
            if _is_valid_citation(inner, allowed_ids, pairs):
                kept = True
                return match.group(0)
            stripped = True
            return ""
        if match.group("bare").lower() in allowed_ids:
            kept = True
            return match.group(0)
        stripped = True
        return "[source removed]"

    cleaned = _CITATION_TOKEN_RE.sub(_replace, text)
    if stripped:
        # Tidy the gaps left behind; untouched replies keep their quotes verbatim
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([.,;!?])", r"\1", cleaned)
    return cleaned.strip(), stripped, kept


def strip_citations(text: str) -> str:
    """Remove `[conversation | segment]` citations from an already validated reply."""
    cleaned = re.sub(r"\s*\[[^\[\]]*\]", lambda m: "" if (
        "|" in m.group(0) or _ENTITY_ID_RE.search(m.group(0))
    ) else m.group(0), text)
    return cleaned.strip() or text


_BRACKETED_ID_RE = re.compile(
    rf"\s*[\[(][^\[\]()]*{_ENTITY_ID}[^\[\]()]*[\])]", re.IGNORECASE
)


def validate_companion_response(
    raw_reply: str,
    *,
    language: str,
    personality: PersonalityConfig,
    retrieved_results: Sequence[MemorySearchResult],
) -> ValidationResult:
    """Validate a companion reply: citations move out of the text and into `sources`.

    Small talk needs no memory, so a reply without citations is allowed but reported as
    `grounded=False`. Only memories the model cited are returned as sources.
    """
    flags = ["companion_mode"]
    evidence = [item for item in retrieved_results if item.memory_type != MemoryType.GENERATED]
    if len(evidence) < len(retrieved_results):
        flags.append("filtered_generated_memory")

    raw = _HISTORY_TAG_RE.sub("", raw_reply or "").strip()
    cited_ids = {token.lower() for token in _ENTITY_ID_RE.findall(raw)}
    if cited_ids - _collect_allowed_ids(evidence):
        flags.append("stripped_invalid_citation")
    reply = _ENTITY_ID_RE.sub("", _BRACKETED_ID_RE.sub("", raw))
    reply = re.sub(r"[ \t]{2,}", " ", reply).strip()

    def _fixed(text: str, flag: str, *, abstained: bool) -> ValidationResult:
        return ValidationResult(
            reply=text, grounded=True, abstained=abstained, confidence=0.0,
            validation_flags=[*flags, flag],
        )

    if not reply:
        return _fixed(
            personality.abstention_messages.for_language(language), "empty_llm_reply", abstained=True
        )
    if personality.disclosure_rules.do_not_claim_consciousness and _has_consciousness_claim(reply):
        return _fixed(
            personality.ai_identity_notices.for_language(language),
            "consciousness_claim_blocked",
            abstained=False,
        )

    cited = [
        item
        for item in evidence
        if cited_ids
        & {sid.lower() for sid in (item.segment_id, item.citation.segment_id, *item.segment_ids)}
    ]
    if not cited and _has_ungrounded_memory_claim(reply):
        return _fixed(
            personality.abstention_messages.for_language(language),
            "ungrounded_memory_claim",
            abstained=True,
        )
    sources = extract_chat_sources(cited)
    if not sources:
        flags.append("no_memory_used")
    return ValidationResult(
        reply=reply,
        grounded=bool(sources),
        abstained=False,
        confidence=round(max((src.confidence for src in sources), default=0.0), 4),
        sources=sources,
        validation_flags=flags,
    )


def _without_evidence_quotes(text: str, results: Sequence[MemorySearchResult]) -> str:
    """Drop verbatim quotes of retrieved turns, so safety checks see only the AI's own words."""
    evidence = [
        " ".join(raw.split())
        for item in results
        for raw in (item.text, *(turn.text_original for turn in item.turns))
    ]
    cleaned = " ".join(text.split())
    for raw in evidence:
        if raw:  # whole turns first: they may contain quotation marks themselves
            cleaned = cleaned.replace(f'"{raw}"', " ")

    def _drop(match: re.Match[str]) -> str:
        span = match.group(1).strip().removesuffix("...").strip()
        return " " if span and any(span in raw for raw in evidence) else match.group(0)

    return _QUOTED_SPAN_RE.sub(_drop, cleaned)


def _is_abstention_reply(text: str) -> bool:
    """True when the reply only says nothing was found ("..., but she said X" is an answer)."""
    return not _CONTRAST_RE.search(text) and any(p.search(text) for p in _ABSTENTION_PATTERNS)


def _has_consciousness_claim(text: str) -> bool:
    return any(pattern.search(text) for pattern in _CONSCIOUSNESS_PATTERNS)


def _has_ungrounded_memory_claim(text: str) -> bool:
    return any(pattern.search(text) for pattern in _UNGROUNDED_MEMORY_CLAIM_PATTERNS)


def validate_response(
    raw_reply: str,
    *,
    language: str,
    personality: PersonalityConfig,
    retrieved_results: Sequence[MemorySearchResult],
    use_rag: bool = True,
    min_retrieval_confidence: float = 0.25,
) -> ValidationResult:
    """Validate an LLM reply for grounding, exact citations, abstention, and AI disclosure."""
    flags: list[str] = []

    non_generated: list[MemorySearchResult] = [
        item for item in retrieved_results if item.memory_type != MemoryType.GENERATED
    ]
    if len(non_generated) < len(retrieved_results):
        flags.append("filtered_generated_memory")

    # 1. Abstention gate for RAG mode
    if use_rag:
        if not non_generated:
            flags.append("no_matching_memory")
            return ValidationResult(
                reply=personality.abstention_messages.for_language(language),
                grounded=True,
                abstained=True,
                confidence=0.0,
                sources=[],
                validation_flags=flags,
            )
        top_conf = max(item.confidence for item in non_generated)
        if top_conf < min_retrieval_confidence:
            flags.append("low_confidence_abstention")
            return ValidationResult(
                reply=personality.abstention_messages.for_language(language),
                grounded=True,
                abstained=True,
                confidence=round(top_conf, 4),
                sources=[],
                validation_flags=flags,
            )

    # Models sometimes copy the tag that prompt_builder puts on earlier assistant turns
    reply_text = _HISTORY_TAG_RE.sub("", raw_reply or "").strip()
    if not reply_text:
        flags.append("empty_llm_reply")
        return ValidationResult(
            reply=personality.abstention_messages.for_language(language),
            grounded=True,
            abstained=True,
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    # 2. Block consciousness / human-identity claims
    own_words = _without_evidence_quotes(reply_text, non_generated)
    if personality.disclosure_rules.do_not_claim_consciousness and _has_consciousness_claim(
        own_words
    ):
        flags.append("consciousness_claim_blocked")
        return ValidationResult(
            reply=personality.ai_identity_notices.for_language(language),
            grounded=True,
            abstained=False,
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    # 3. Strip any fabricated/invalid conversation or segment IDs
    allowed_ids = _collect_allowed_ids(non_generated) if use_rag else set()
    allowed_pairs = _collect_allowed_pairs(non_generated) if use_rag else {}
    reply_text, stripped_citations, has_citation = _strip_invalid_citations(
        reply_text, allowed_ids, allowed_pairs
    )
    if stripped_citations:
        flags.append("stripped_invalid_citation")

    # 4. No-RAG mode (Experiment 1): block fabricated recorded-memory claims
    if not use_rag:
        if _has_ungrounded_memory_claim(reply_text):
            flags.append("ungrounded_memory_claim")
            return ValidationResult(
                reply=personality.abstention_messages.for_language(language),
                grounded=False,
                abstained=True,
                confidence=0.0,
                sources=[],
                validation_flags=flags,
            )
        flags.append("no_rag_mode")
        return ValidationResult(
            reply=reply_text or personality.abstention_messages.for_language(language),
            grounded=False,
            abstained=not reply_text or _is_abstention_reply(reply_text),
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    # 5. Grounded RAG mode: attach exact verified provenance from Phase 2 results
    sources = extract_chat_sources(non_generated)
    if not sources:
        flags.append("no_valid_sources")
        return ValidationResult(
            reply=personality.abstention_messages.for_language(language),
            grounded=True,
            abstained=True,
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    if not reply_text:
        flags.append("empty_after_citation_strip")
        reply_text = personality.abstention_messages.for_language(language)
        return ValidationResult(
            reply=reply_text,
            grounded=True,
            abstained=True,
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    # 6. The model itself found no answer in the evidence: do not present it as sourced
    if not has_citation and _is_abstention_reply(own_words):
        flags.append("llm_abstained")
        return ValidationResult(
            reply=reply_text,
            grounded=True,
            abstained=True,
            confidence=0.0,
            sources=[],
            validation_flags=flags,
        )

    top_confidence = round(max(src.confidence for src in sources), 4)
    return ValidationResult(
        reply=reply_text,
        grounded=True,
        abstained=False,
        confidence=top_confidence,
        sources=sources,
        validation_flags=flags,
    )
