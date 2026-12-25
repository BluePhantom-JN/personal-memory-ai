"""Export verified call transcripts as the Phase 2 inputs `speaker_segments.jsonl` and `conversations.jsonl`.

Reads the `*_verified.jsonl` files saved by the Audio Validator (pilot and batch) and writes under
data/curated/. Only turns that are verified, not rejected, transcribed, and assigned to a speaker
are exported. Raw ASR text is never used in place of a reviewed transcript.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable

from app.ingestion.text_processor import detect_language, write_jsonl

DEFAULT_INPUTS = (
    Path("data/intermediate/pilot_outputs/pilot_asr_verified.jsonl"),
    Path("data/intermediate/transcripts/batch_transcripts_verified.jsonl"),
)
OVERLAP_TOLERANCE_SEC = 0.05
_CALL_TIMESTAMP_RE = re.compile(r"_(\d{14})\.\w+$")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
    if path.name.startswith("batch_"):
        # Older batch runs numbered recordings from conv_0001, the same as the pilot.
        for row in rows:
            for key in ("conversation_id", "segment_id"):
                if str(row.get(key, "")).startswith("conv_"):
                    row[key] = f"batch_{row[key]}"
    return rows


def load_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load verified files, keeping each recording once: the copy with the most verified turns."""
    best: dict[Any, tuple[int, list[dict[str, Any]]]] = {}
    for path in paths:
        by_file: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in _read_rows(path):
            by_file[row.get("source_file")].append(row)
        for source_file, rows in by_file.items():
            verified = sum(row.get("verified") is True for row in rows)
            if source_file not in best or verified > best[source_file][0]:
                best[source_file] = (verified, rows)
    return [row for _, rows in best.values() for row in rows]


def fill_missing_overlaps(rows: list[dict[str, Any]]) -> None:
    """Compute `overlapping` for rows without it (pilot files) from the other speaker's turns."""
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_file[row["source_file"]].append(row)
    for row in rows:
        if row.get("overlapping") is not None:
            continue
        row["overlapping"] = any(
            other.get("speaker_raw") != row.get("speaker_raw")
            and min(row["end"], other["end"]) - max(row["start"], other["start"])
            > OVERLAP_TOLERANCE_SEC
            for other in by_file[row["source_file"]]
        )


def _skip_reason(row: dict[str, Any]) -> str | None:
    if row.get("rejected"):
        return "rejected"
    if row.get("verified") is not True:
        return "not_verified"
    if not (row.get("text_original") or "").strip():
        return "no_transcript"
    if not (row.get("speaker") or "").strip():
        return "no_speaker"
    return None


def _call_datetime(source_file: str) -> tuple[str | None, str | None]:
    """Read the call date and time from a `..._YYYYMMDDHHMMSS.wav` recording name."""
    match = _CALL_TIMESTAMP_RE.search(source_file)
    if match:
        try:
            parsed = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
        except ValueError:
            return None, None
        return parsed.date().isoformat(), parsed.strftime("%H:%M:%S")
    return None, None


def _conversation_language(languages: set[str]) -> str:
    languages = languages - {"unknown"}
    if len(languages) > 1:
        return "ta-en"
    return next(iter(languages), "unknown")


def build_transcripts(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (conversations, segments, summary) for the Phase 2 loader."""
    fill_missing_overlaps(rows)
    by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_conversation[row["conversation_id"]].append(row)

    clashes = [
        cid for cid, items in by_conversation.items() if len({r["source_file"] for r in items}) > 1
    ]
    if clashes:
        raise ValueError(f"One conversation_id is used by different recordings: {clashes[:5]}")
    ids = Counter(row["segment_id"] for row in rows)
    repeated = [segment_id for segment_id, count in ids.items() if count > 1]
    if repeated:
        raise ValueError(f"Duplicate segment_id values: {repeated[:5]}")

    conversations: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for conversation_id, items in by_conversation.items():
        source_file = items[0]["source_file"]
        date, time = _call_datetime(source_file)
        kept: list[dict[str, Any]] = []
        complete = True
        # turn_index counts skipped turns too, so gaps in a partly reviewed call stay visible.
        for turn_index, row in enumerate(sorted(items, key=lambda r: (r["start"], r["end"]))):
            reason = _skip_reason(row)
            if reason:
                skipped[reason] += 1
                complete = complete and reason == "rejected"
                continue
            text = row["text_original"].strip()
            kept.append(
                {
                    "conversation_id": conversation_id,
                    "segment_id": row["segment_id"],
                    "turn_index": turn_index,
                    "source_file": source_file,
                    "source_type": "audio",
                    "speaker": row["speaker"].strip(),
                    "start": row["start"],
                    "end": row["end"],
                    "date": date,
                    "time": time,
                    "text_original": text,
                    "language": detect_language(text),
                    "overlapping": bool(row["overlapping"]),
                    "verified": True,
                }
            )
        if not kept:
            continue
        segments.extend(kept)
        conversations.append(
            {
                "conversation_id": conversation_id,
                "source_file": source_file,
                "source_type": "audio",
                "language": _conversation_language({seg["language"] for seg in kept}),
                "date": date,
                "speakers": sorted({seg["speaker"] for seg in kept}),
                "message_count": len(kept),
                "verified": complete,
            }
        )

    summary = {
        "input_segments": len(rows),
        "exported_segments": len(segments),
        "exported_conversations": len(conversations),
        "partly_reviewed_conversations": sum(not conv["verified"] for conv in conversations),
        "speakers": dict(Counter(seg["speaker"] for seg in segments)),
        "skipped": dict(skipped),
    }
    return conversations, segments, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, action="append", help="Verified JSONL (repeatable).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated"))
    parser.add_argument("--overwrite", action="store_true", help="Replace a previous export.")
    parser.add_argument(
        "--skip-list",
        type=Path,
        help="Only write the recordings in the input to this skip_files.txt for the batch notebook.",
    )
    args = parser.parse_args(argv)

    inputs = args.input or [path for path in DEFAULT_INPUTS if path.exists()]
    try:
        if not inputs:
            raise FileNotFoundError("No *_verified.jsonl found; save one in the Audio Validator first.")
        rows = load_rows(inputs)
        if args.skip_list:
            names = sorted({row["source_file"] for row in rows})
            args.skip_list.parent.mkdir(parents=True, exist_ok=True)
            args.skip_list.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
            print(json.dumps({"skip_list": args.skip_list.as_posix(), "recordings": len(names)}, indent=2))
            return
        outputs = [args.out_dir / "conversations.jsonl", args.out_dir / "speaker_segments.jsonl"]
        existing = [path.name for path in outputs if path.exists()]
        if existing and not args.overwrite:
            raise FileExistsError(f"{existing} already exist; pass --overwrite to replace them.")
        conversations, segments, summary = build_transcripts(rows)
        if not segments:
            raise ValueError(f"No verified turns to export. Skipped: {summary['skipped']}")
        write_jsonl(outputs[0], conversations)
        write_jsonl(outputs[1], segments)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
