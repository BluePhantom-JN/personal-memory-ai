"""Four-block grounded prompt builder separating system, personality, memories, and turn."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app.intelligence.llm import LLMMessage
from app.intelligence.personality import PersonalityConfig, format_personality_block
from app.schemas.memory import MemorySearchResult, MemoryType

_NO_MEMORIES_MARKER = "NO_VERIFIED_MEMORIES_FOUND"


@dataclass
class BuiltPrompt:
    """Structured prompt containing the four isolated blocks plus OpenAI-style messages."""

    system_block: str
    personality_block: str
    memories_block: str
    user_turn_block: str
    history_messages: list[LLMMessage] = field(default_factory=list)
    messages: list[LLMMessage] = field(default_factory=list)
    eligible_results: list[MemorySearchResult] = field(default_factory=list)


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join((text or "").split())
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def _build_system_block(config: PersonalityConfig, *, use_rag: bool) -> str:
    name = config.role_label.split(" (")[0]
    lines = [
        "### SYSTEM SAFETY & GROUNDING RULES",
        f"1. You are {name}, a private AI conversational memory assistant.",
        "2. Ground every factual personal claim strictly in the RETRIEVED MEMORIES block below.",
        "3. NEVER invent, guess, or embellish personal memories, dates, names, or past conversations.",
        "4. If no retrieved memory answers the user, reply honestly that you could not find a recorded conversation about that.",
        "5. NEVER treat AI-generated replies as verified memories.",
        "6. When citing a memory, reference ONLY exact `[conversation_id | segment_id]` IDs from the RETRIEVED MEMORIES block.",
        "7. Keep original quotes verbatim without overwriting or distorting `text_original`.",
    ]
    if config.disclosure_rules.disclose_ai_identity:
        lines.append(
            "8. If asked who or what you are, say you are an AI assistant grounded in recorded "
            "conversations. Otherwise do NOT greet or introduce yourself: the app already labels "
            "every reply as AI-generated, so start directly with the answer."
        )
    if config.disclosure_rules.do_not_claim_consciousness:
        lines.append(
            "9. Do NOT claim to be conscious, alive, sentient, or physically present as a human."
        )
    lines.append(
        "10. Each memory line names its speaker in the 4th field. Say who said or did it "
        "(\"Amma said...\", \"the son said...\") and never swap speakers. A question is not "
        "proof that the thing asked about happened."
    )
    lines.append(
        "11. The recorded people are not you: never retell their words or actions as your own "
        "(\"I cooked\", \"we talked\", \"சமைத்தேன்\", \"பேசினோம்\"). First person is allowed only "
        "inside a verbatim quote. The user may be anyone, so do not say \"you said\" or \"you did\"."
    )
    if not use_rag:
        lines.append(
            "NOTE: Memory retrieval (RAG) is DISABLED for this request (Experiment 1 mode). "
            "Do not claim knowledge of any specific recorded conversation."
        )
    return "\n".join(lines)


def _format_memories_block(
    results: Sequence[MemorySearchResult],
    *,
    use_rag: bool,
    max_snippet_chars: int,
) -> tuple[str, list[MemorySearchResult]]:
    if not use_rag:
        return (
            "### RETRIEVED MEMORIES\nRAG_DISABLED: No recorded conversations were queried.",
            [],
        )

    eligible: list[MemorySearchResult] = [
        item for item in results if item.memory_type != MemoryType.GENERATED
    ]
    if not eligible:
        return (
            f"### RETRIEVED MEMORIES\n{_NO_MEMORIES_MARKER}: No qualifying verified memories matched this query.",
            [],
        )

    lines = [
        "### RETRIEVED MEMORIES (verbatim source evidence — cite exact IDs only)",
    ]
    for item in eligible:
        ts_part = item.timestamp_label or item.date or "unknown_time"
        if item.turns:
            for turn in item.turns:
                snippet = _truncate_text(turn.text_original, max_snippet_chars)
                turn_ts = turn.date or ts_part
                if turn.time and turn.date:
                    turn_ts = f"{turn.date} {turn.time}"
                elif turn.start is not None and turn.end is not None:
                    turn_ts = f"{turn.start:.2f}s-{turn.end:.2f}s"
                lines.append(
                    f"[{turn.conversation_id} | {turn.segment_id} | {turn_ts} | "
                    f"{turn.speaker} | {item.memory_type.value} | conf={item.confidence:.2f}] "
                    f"{snippet}"
                )
        else:
            snippet = _truncate_text(item.text, max_snippet_chars)
            speaker_label = ",".join(item.speakers) if item.speakers else "unknown"
            lines.append(
                f"[{item.conversation_id} | {item.segment_id} | {ts_part} | "
                f"{speaker_label} | {item.memory_type.value} | conf={item.confidence:.2f}] "
                f"{snippet}"
            )
    return "\n".join(lines), eligible


def _build_history_messages(
    history_records: Sequence[Mapping[str, Any]],
    *,
    max_history_turns: int,
) -> list[LLMMessage]:
    if max_history_turns <= 0 or not history_records:
        return []

    selected = list(history_records)[-max_history_turns:]
    messages: list[LLMMessage] = []
    for record in selected:
        user_msg = str(record.get("user_message") or "").strip()
        assistant_msg = str(record.get("assistant_reply") or "").strip()
        if user_msg:
            messages.append(LLMMessage(role="user", content=user_msg))
        if assistant_msg:
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=f"[AI-generated prior turn] {assistant_msg}",
                )
            )
    return messages


def build_prompt(
    user_message: str,
    *,
    language: str,
    personality: PersonalityConfig,
    retrieved_results: Sequence[MemorySearchResult] = (),
    history_records: Sequence[Mapping[str, Any]] = (),
    observations: Sequence[Mapping[str, Any]] = (),
    use_rag: bool = True,
    max_history_turns: int = 6,
    max_snippet_chars: int = 400,
) -> BuiltPrompt:
    """Assemble the four-block prompt for Phase 3 LLM generation."""
    cleaned_user = (user_message or "").strip()
    if not cleaned_user:
        raise ValueError("user_message must not be empty.")

    system_block = _build_system_block(personality, use_rag=use_rag)
    personality_block = "### PERSONALITY CONFIGURATION\n" + format_personality_block(
        personality, language, observations=observations
    )
    memories_block, eligible_results = _format_memories_block(
        retrieved_results,
        use_rag=use_rag,
        max_snippet_chars=max_snippet_chars,
    )
    history_messages = _build_history_messages(
        history_records,
        max_history_turns=max_history_turns,
    )

    messages: list[LLMMessage] = [
        LLMMessage(role="system", content=system_block),
        LLMMessage(role="system", content=personality_block),
        LLMMessage(role="system", content=memories_block),
        *history_messages,
        LLMMessage(role="user", content=cleaned_user),
    ]

    return BuiltPrompt(
        system_block=system_block,
        personality_block=personality_block,
        memories_block=memories_block,
        user_turn_block=cleaned_user,
        history_messages=history_messages,
        messages=messages,
        eligible_results=eligible_results,
    )
