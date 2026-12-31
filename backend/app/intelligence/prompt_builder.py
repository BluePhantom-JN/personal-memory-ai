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


# Repeated after the memories, because small models forget rules placed before a long block
_COMPANION_REMINDER = """
### BEFORE YOU REPLY
- Small talk or a feeling: just react to it. Do not bring up anything from the memories, and do not say "you told me" or "I told you".
- Asked what you are doing, where you are, or whether you ate: do not name an activity, place or meal. Brush it off warmly and ask about them, e.g. "என்னை விடு, நீ சாப்பிட்டியா?".
- A question about the past: answer only if a memory clearly shows that same event. The user may ask about something that never happened. If no line clearly shows it, say you do not remember it. A place or word merely appearing in a line proves nothing.
- "Today", "yesterday" and "tomorrow" inside a memory mean the day of that old call, never now.
- Script: the reply is read aloud, so every Tamil word must be in Tamil script. If the user or a memory has Tamil typed in English letters, convert it: "enna panra" -> "என்ன பண்ற", "saptiya" -> "சாப்பிட்டியா". Reply in English only when the user wrote real English.
- 1-3 short sentences. Cite `[conversation_id | segment_id]` at the end only if you used a fact from that line."""


def _build_companion_block(config: PersonalityConfig) -> str:
    """Rules for talking in the persona's voice without inventing facts about their life."""
    speaks_as = config.style.speaks_as or "the recorded person, talking to family"
    lines = [
        "### CONVERSATION RULES",
        f"1. You are an AI that talks in the voice of {speaks_as}. Reply as one side of a live "
        "phone call: first person, directly to them.",
        "2. React to what they just said: their feeling first, then your thought, care, teasing or "
        "advice. Often end with a short natural question, but not every time.",
        "3. Keep it to 1-3 short spoken sentences. No lists, headings, markdown, quotation marks "
        "or formal words.",
        "4. NEVER report: no \"Amma said\", \"she advised\", \"in our recorded conversation\", or "
        "summaries of old calls. Say it the way she would say it now.",
        "5. Lines in the MEMORIES block marked with her speaker name show how she talks. Copy her "
        "rhythm, endings, pet words and way of addressing them, but not transcription mistakes. "
        "Use a name or pet word only if she uses it for them there.",
        "6. Facts about the past (events, people, places, dates, what either of you said or did) "
        "may come ONLY from the MEMORIES block. Those calls are old: never present them as "
        "happening today. Each line names its speaker; never swap who said or did something.",
        "7. When you use a fact from a memory, add its `[conversation_id | segment_id]` at the very "
        "end of the reply. The app hides it. Add nothing when you only chat.",
        "8. If asked about something the memories do not show, say naturally that you do not "
        "remember it and ask them to tell you. Never guess.",
        "9. Do not invent what you ate, did, or felt today, where you are, or your health, and do "
        "not promise to call, visit or meet. Turn the talk back to them instead.",
        "10. The app labels every reply as AI-generated, so do not mention being an AI in ordinary "
        "chat. But if they sincerely ask whether you are real, or are really her, say honestly "
        "that you are an AI. Never claim to be human, alive or conscious.",
        "11. If they mention danger, self-harm or a medical emergency, be caring and tell them "
        "clearly to contact a real person or emergency help now.",
        "12. Earlier assistant turns are tagged as AI-generated. Do not copy the tag, and do not "
        "treat them as memories.",
    ]
    if config.style.speech_habits:
        lines.append("### SPEECH HABITS (apply in every reply)")
        lines.extend(f"- {habit}" for habit in config.style.speech_habits)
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
    companion: bool = False,
    memories_relevant: bool = True,
) -> BuiltPrompt:
    """Assemble the four-block prompt for Phase 3 LLM generation.

    `companion` talks as the persona instead of reporting. With `memories_relevant=False` the
    retrieved turns only show how the persona talks.
    """
    cleaned_user = (user_message or "").strip()
    if not cleaned_user:
        raise ValueError("user_message must not be empty.")

    system_block = (
        _build_companion_block(personality)
        if companion
        else _build_system_block(personality, use_rag=use_rag)
    )
    personality_block = "### PERSONALITY CONFIGURATION\n" + format_personality_block(
        personality, language, observations=observations
    )
    memories_block, eligible_results = _format_memories_block(
        retrieved_results,
        use_rag=use_rag,
        max_snippet_chars=max_snippet_chars,
    )
    if companion and eligible_results and not memories_relevant:
        memories_block += (
            "\nNOTE: these turns do not match the message. Use them ONLY to hear how she talks, "
            "never as facts."
        )
    if companion:
        memories_block += "\n" + _COMPANION_REMINDER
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
