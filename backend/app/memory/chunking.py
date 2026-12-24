"""Conversational window chunking with Q&A pairing and session boundary splits."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

from app.schemas.memory import (
    ConversationChunk,
    ConversationRecord,
    MemoryType,
    SegmentRecord,
    normalize_memory_type,
)

_SESSION_GAP_SECONDS = 300.0

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d/%m/%y",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%d-%m-%Y",
    "%d-%m-%y",
)


def _coerce_conversation(
    conversation: ConversationRecord | Mapping[str, Any] | None,
) -> ConversationRecord | None:
    if conversation is None:
        return None
    if isinstance(conversation, ConversationRecord):
        return conversation
    return ConversationRecord.model_validate(dict(conversation))


def _coerce_segment(segment: SegmentRecord | Mapping[str, Any]) -> SegmentRecord:
    if isinstance(segment, SegmentRecord):
        return segment
    return SegmentRecord.model_validate(dict(segment))


def _normalize_date_token(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return cleaned


def _format_whatsapp_timestamp(date: str | None, time: str | None) -> str | None:
    parts = [p.strip() for p in (date, time) if isinstance(p, str) and p.strip()]
    return " ".join(parts) or None


def _is_session_boundary(prev_seg: SegmentRecord, curr_seg: SegmentRecord) -> bool:
    prev_date = _normalize_date_token(prev_seg.date)
    curr_date = _normalize_date_token(curr_seg.date)
    if prev_date is not None and curr_date is not None and prev_date != curr_date:
        return True

    if prev_seg.end is not None and curr_seg.start is not None:
        if (curr_seg.start - prev_seg.end) > _SESSION_GAP_SECONDS:
            return True
    elif prev_seg.start is not None and curr_seg.start is not None:
        if (curr_seg.start - prev_seg.start) > _SESSION_GAP_SECONDS:
            return True

    return False


def _derive_chunk_language(
    window: Sequence[SegmentRecord],
    conversation: ConversationRecord | None,
) -> str:
    langs = {seg.language for seg in window if seg.language and seg.language != "unknown"}
    if "ta-en" in langs or ({"ta", "en"} <= langs):
        return "ta-en"
    if "ta" in langs:
        return "ta"
    if "en" in langs:
        return "en"
    if conversation is not None and conversation.language:
        return conversation.language
    return "unknown"


def _derive_chunk_memory_type(
    window: Sequence[SegmentRecord],
    source_verified: bool,
    conversation: ConversationRecord | None,
) -> MemoryType:
    if not source_verified:
        return MemoryType.UNCERTAIN
    if any(seg.memory_type == MemoryType.UNCERTAIN for seg in window):
        return MemoryType.UNCERTAIN
    if any(seg.memory_type == MemoryType.DERIVED for seg in window):
        return MemoryType.DERIVED
    if (
        conversation is not None
        and conversation.memory_type == MemoryType.UNCERTAIN
    ):
        return MemoryType.UNCERTAIN
    if (
        conversation is not None
        and conversation.memory_type == MemoryType.DERIVED
        and all(seg.memory_type is None for seg in window)
    ):
        return MemoryType.DERIVED
    return MemoryType.VERIFIED


def _build_chunk(
    window: Sequence[SegmentRecord],
    chunk_index: int,
    conversation: ConversationRecord | None,
) -> ConversationChunk:
    conversation_id = (
        conversation.conversation_id
        if conversation is not None
        else window[0].conversation_id
    )
    chunk_id = f"{conversation_id}_chunk_{chunk_index:04d}"
    segment_ids = [seg.segment_id for seg in window]
    speakers = list(dict.fromkeys(seg.speaker for seg in window))
    language = _derive_chunk_language(window, conversation)
    topic = conversation.topic if conversation is not None else None

    starts = [seg.start for seg in window if seg.start is not None]
    ends = [seg.end for seg in window if seg.end is not None]
    start_time = min(starts) if starts else None
    end_time = max(ends) if ends else None

    first_date = next((seg.date for seg in window if seg.date), None)
    date = first_date or (conversation.date if conversation is not None else None)
    time = next((seg.time for seg in window if seg.time), None)

    source_type = next(
        (seg.source_type for seg in window if seg.source_type),
        conversation.source_type if conversation is not None else "unknown",
    )

    if start_time is not None or end_time is not None:
        start_timestamp = f"{start_time:.2f}s" if start_time is not None else None
        end_timestamp = f"{end_time:.2f}s" if end_time is not None else None
    else:
        start_timestamp = _format_whatsapp_timestamp(window[0].date or date, window[0].time)
        end_timestamp = _format_whatsapp_timestamp(window[-1].date or date, window[-1].time)

    mother_turns = sum(1 for seg in window if seg.speaker == "mother")
    turn_count = len(window)
    source_verified = turn_count > 0 and all(seg.verified is True for seg in window)
    memory_type = _derive_chunk_memory_type(window, source_verified, conversation)
    text = "\n".join(f"{seg.speaker}: {seg.text_original}" for seg in window)

    return ConversationChunk(
        chunk_id=chunk_id,
        conversation_id=conversation_id,
        segment_ids=segment_ids,
        speakers=speakers,
        language=language,
        topic=topic,
        start_time=start_time,
        end_time=end_time,
        date=date,
        time=time,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        mother_turns=mother_turns,
        turn_count=turn_count,
        source_verified=source_verified,
        source_type=source_type,
        memory_type=memory_type,
        text=text,
    )


def chunk_conversation_segments(
    segments: Sequence[SegmentRecord | Mapping[str, Any]],
    min_turns: int = 3,
    max_turns: int = 8,
    overlap_turns: int = 2,
    conversation: ConversationRecord | Mapping[str, Any] | None = None,
) -> list[ConversationChunk]:
    """Chunk conversation turns into overlapping 3-8 turn windows.

    Enforces:
    - `1 <= min_turns <= max_turns` and `0 <= overlap_turns < min_turns`
    - Skipping `generated` conversations and `generated` segments
    - Chronological ordering via `(turn_index, original_position)`
    - Preserving short (`< min_turns`) conversations as a single chunk
    - Q&A pairing (`?` extension within `[min_turns, max_turns]`)
    - Non-overlapping session splits on date changes or `>300s` audio gaps
    - Clean loop termination and tail safeguard so all chunks satisfy `[min_turns, max_turns]`
    """
    if min_turns < 1 or max_turns < min_turns:
        raise ValueError(
            f"Invalid chunk turn bounds: min_turns={min_turns}, max_turns={max_turns}"
        )
    if overlap_turns < 0 or overlap_turns >= min_turns:
        raise ValueError(
            f"Invalid overlap_turns={overlap_turns}: must satisfy 0 <= overlap_turns < min_turns ({min_turns})"
        )

    if not segments:
        return []

    conv_record = _coerce_conversation(conversation)
    if conv_record is not None and conv_record.memory_type == MemoryType.GENERATED:
        return []

    indexed_eligible: list[tuple[int, int, SegmentRecord]] = []
    for pos, raw_seg in enumerate(segments):
        if isinstance(raw_seg, Mapping):
            raw_mt = raw_seg.get("memory_type")
            if raw_mt is not None and normalize_memory_type(raw_mt) == MemoryType.GENERATED:
                continue
        seg = _coerce_segment(raw_seg)
        if seg.memory_type == MemoryType.GENERATED:
            continue
        sort_turn = seg.turn_index if seg.turn_index is not None else pos
        indexed_eligible.append((sort_turn, pos, seg))

    if not indexed_eligible:
        return []

    indexed_eligible.sort(key=lambda item: (item[0], item[1]))
    eligible = [item[2] for item in indexed_eligible]
    total = len(eligible)

    if total < min_turns:
        return [_build_chunk(eligible, 1, conv_record)]

    chunks: list[ConversationChunk] = []
    start = 0
    chunk_idx = 1

    while start < total:
        remaining = total - start
        max_end = min(total, start + max_turns)

        # Look for a session boundary (date change or >300s gap) within [start + 1, max_end)
        split_idx: int | None = None
        for idx in range(start + 1, max_end):
            if _is_session_boundary(eligible[idx - 1], eligible[idx]):
                if (idx - start) >= min_turns:
                    split_idx = idx
                    break

        split_at_boundary = False
        if split_idx is not None:
            window_end = split_idx
            split_at_boundary = True
        elif remaining <= max_turns:
            window_end = total
        else:
            # Leave 1 turn of headroom when max_turns > min_turns so trailing '?' can pair its answer
            target_turns = max_turns - 1 if max_turns > min_turns else max_turns
            window_end = min(total, start + target_turns)
            if (
                window_end < total
                and (window_end - start) < max_turns
                and eligible[window_end - 1].text_original.rstrip().endswith("?")
                and not _is_session_boundary(eligible[window_end - 1], eligible[window_end])
            ):
                window_end += 1

            if window_end < total and _is_session_boundary(
                eligible[window_end - 1], eligible[window_end]
            ):
                split_at_boundary = True

        window = eligible[start:window_end]
        chunks.append(_build_chunk(window, chunk_idx, conv_record))
        chunk_idx += 1

        if window_end >= total:
            break

        if split_at_boundary:
            next_start = window_end
        else:
            next_start = max(start + 1, window_end - overlap_turns)

        if (total - next_start) < min_turns:
            next_start = max(start + 1, total - min_turns)

        start = next_start

    return chunks
