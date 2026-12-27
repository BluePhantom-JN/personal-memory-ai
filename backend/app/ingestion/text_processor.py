"""Parse exported WhatsApp .txt chats into curated JSONL conversation/segment records.

Supports both Android (`DD/MM/YY, HH:MM - Sender: Message`) and iOS
(`[DD/MM/YY, HH:MM:SS] Sender: Message`) formats, multiline messages, and Tamil/English script.
Always preserves `text_original` unmodified.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

# Android: 12/05/24, 9:30 pm - Name: Message
_ANDROID_RE = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[apAP][mM])?)\s*-\s*([^:]+):\s*(.*)$"
)
# iOS: [12/05/24, 9:30:15 PM] Name: Message
_IOS_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[apAP][mM])?)\]\s*([^:]+):\s*(.*)$"
)
_SYSTEM_MARKERS = (
    "messages and calls are end-to-end encrypted",
    "<media omitted>",
    "this message was deleted",
    "you deleted this message",
    "image omitted",
    "audio omitted",
    "video omitted",
    "sticker omitted",
)


def detect_language(text: str) -> str:
    """Lightweight Unicode script detector for Tamil / English / mixed."""
    has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in text)
    has_latin = any(("a" <= ch.lower() <= "z") for ch in text)
    if has_tamil and has_latin:
        return "ta-en"
    if has_tamil:
        return "ta"
    if has_latin:
        return "en"
    return "unknown"


def _is_system_noise(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in _SYSTEM_MARKERS)


def _map_speaker(sender: str, names: dict[str, str | None]) -> str:
    """Return the speaker label whose exact WhatsApp name matches, else the sender unchanged."""
    cleaned = sender.strip()
    for label, name in names.items():
        if name and cleaned.lower() == name.strip().lower():
            return label
    return cleaned


def parse_whatsapp_file(
    txt_path: Path,
    conversation_id: str,
    mother_name: str | None = None,
    son_name: str | None = None,
    *,
    primary_speaker: str = "mother",
    counterpart_speaker: str = "son",
    show_progress: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse one chat. `mother_name` / `son_name` are the primary / counterpart sender names."""
    names = {primary_speaker: mother_name, counterpart_speaker: son_name}
    raw_lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    messages: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in tqdm(
        raw_lines,
        desc="Parsing WhatsApp lines",
        unit="line",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        line = raw_line.lstrip("\ufeff\u200e").rstrip()
        match = _ANDROID_RE.match(line) or _IOS_RE.match(line)
        if match:
            if current and not _is_system_noise(current["text_original"]):
                messages.append(current)
            date_str, time_str, sender, body = match.groups()
            current = {
                "conversation_id": conversation_id,
                "date": date_str,
                "time": time_str,
                "raw_sender": sender.strip(),
                "speaker": _map_speaker(sender, names),
                "text_original": body.strip(),
            }
        elif current is not None:
            # Multiline continuation of the previous WhatsApp message
            if line.strip():
                current["text_original"] = f"{current['text_original']}\n{line.strip()}"

    if current and not _is_system_noise(current["text_original"]):
        messages.append(current)

    segments: list[dict[str, Any]] = []
    languages_seen: set[str] = set()
    speakers_seen: set[str] = set()

    for idx, msg in enumerate(messages, start=1):
        lang = detect_language(msg["text_original"])
        if lang != "unknown":
            languages_seen.add(lang)
        speakers_seen.add(msg["speaker"])
        segments.append(
            {
                "conversation_id": conversation_id,
                "segment_id": f"{conversation_id}_msg_{idx:04d}",
                "source_file": str(txt_path.as_posix()),
                "source_type": "whatsapp",
                "speaker": msg["speaker"],
                "date": msg["date"],
                "time": msg["time"],
                "text_original": msg["text_original"],
                "language": lang,
                "verified": True,
            }
        )

    if "ta-en" in languages_seen or ({"ta", "en"} <= languages_seen):
        conv_lang = "ta-en"
    elif "ta" in languages_seen:
        conv_lang = "ta"
    elif "en" in languages_seen:
        conv_lang = "en"
    else:
        conv_lang = "unknown"

    conversation = {
        "conversation_id": conversation_id,
        "source_file": str(txt_path.as_posix()),
        "source_type": "whatsapp",
        "language": conv_lang,
        "speakers": sorted(speakers_seen),
        "message_count": len(segments),
        "verified": True,
    }
    return conversation, segments


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Parse WhatsApp .txt exports into curated JSONL.")
    parser.add_argument("--raw-text", type=Path, default=settings.raw_text_dir / "whatsapp")
    parser.add_argument("--out-dir", type=Path, default=settings.curated_dir)
    parser.add_argument("--primary-speaker", default="mother", help="Label for the remembered person.")
    parser.add_argument(
        "--primary-name", "--mother-name", help="Exact WhatsApp sender name of the primary speaker."
    )
    parser.add_argument("--counterpart-speaker", default="son", help="Label for you.")
    parser.add_argument(
        "--counterpart-name", "--son-name", help="Exact WhatsApp sender name of the counterpart speaker."
    )
    args = parser.parse_args()
    if args.primary_speaker == args.counterpart_speaker:
        parser.error("--primary-speaker and --counterpart-speaker must differ.")

    conversations: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []

    txt_files = sorted(args.raw_text.rglob("*.txt")) if args.raw_text.exists() else []
    with tqdm(
        txt_files,
        desc="Parsing WhatsApp chats",
        unit="file",
        dynamic_ncols=True,
    ) as pbar:
        for idx, txt_path in enumerate(pbar, start=1):
            conv_id = f"wa_{idx:04d}"
            conv, segs = parse_whatsapp_file(
                txt_path,
                conversation_id=conv_id,
                mother_name=args.primary_name,
                son_name=args.counterpart_name,
                primary_speaker=args.primary_speaker,
                counterpart_speaker=args.counterpart_speaker,
                show_progress=True,
            )
            conversations.append(conv)
            all_segments.extend(segs)
            pbar.set_postfix(msgs=len(all_segments), refresh=False)

    write_jsonl(args.out_dir / "whatsapp_conversations.jsonl", conversations)
    write_jsonl(args.out_dir / "whatsapp_segments.jsonl", all_segments)
    print(f"Parsed {len(conversations)} WhatsApp files ({len(all_segments)} messages).")
    unmatched = [c["conversation_id"] for c in conversations if args.primary_speaker not in c["speakers"]]
    if unmatched:
        print(
            f"WARNING: no messages are labelled '{args.primary_speaker}' in {unmatched}. Set --primary-name "
            "to the exact sender name, or move chats with other people out of the input folder.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
