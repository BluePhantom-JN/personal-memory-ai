"""Export verified mother-only segments as voice clips, a dataset, and cloning reference clips.

Reads `*_verified.jsonl` files saved by the Audio Validator and writes under data/curated/:

- voice_dataset.jsonl             local dataset (keeps the original source_file)
- voice_clips/<segment>.wav       one clip per kept segment
- voice_upload/                   the only folder to upload to Kaggle/Colab:
    mother_ref_NN.wav + .txt      best reference clips with their exact transcripts
    voice_dataset.jsonl           same rows without call filenames (they contain phone numbers)

Source audio is opened read-only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence
import wave

from app.ingestion.audio_processor import assess_wav_quality
from app.ingestion.text_processor import detect_language
from app.voice.audio_utils import assert_safe_output_path

DEFAULT_INPUTS = (
    Path("data/intermediate/pilot_outputs/pilot_asr_verified.jsonl"),
    Path("data/intermediate/transcripts/batch_transcripts_verified.jsonl"),
)
DEFAULT_AUDIO_DIRS = (
    Path("data/intermediate/pilot_audio"),
    Path("data/intermediate/normalized_audio"),
)
OVERLAP_TOLERANCE_SEC = 0.05
IDEAL_REFERENCE_SEC = 8.0


def load_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
    return rows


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


def _rejection_reason(row: dict[str, Any], speaker: str, min_sec: float, max_sec: float) -> str | None:
    if row.get("speaker") != speaker:
        return "other_or_unassigned_speaker"
    if row.get("verified") is not True:
        return "not_verified"
    if not (row.get("text_original") or "").strip():
        return "no_transcript"
    if row["overlapping"]:
        return "overlapping"
    duration = row["end"] - row["start"]
    if duration < min_sec:
        return "too_short"
    if duration > max_sec:
        return "too_long"
    return None


def _write_clip(src: Path, dst: Path, start: float, end: float) -> None:
    with wave.open(str(src), "rb") as reader:
        rate = reader.getframerate()
        first = min(int(start * rate), reader.getnframes())
        reader.setpos(first)
        frames = reader.readframes(max(0, int(end * rate) - first))
        with wave.open(str(dst), "wb") as writer:
            writer.setnchannels(reader.getnchannels())
            writer.setsampwidth(reader.getsampwidth())
            writer.setframerate(rate)
            writer.writeframes(frames)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def export_voice_dataset(
    rows: list[dict[str, Any]],
    audio_dirs: Sequence[Path],
    out_dir: Path,
    *,
    speaker: str = "mother",
    min_sec: float = 2.5,
    max_sec: float = 12.0,
    ref_min_sec: float = 5.0,
    max_refs: int = 10,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write clips, dataset, and reference pairs; return a summary with rejection counts."""
    assert_safe_output_path(out_dir, raw_dirs=(Path("./data/raw"),))
    clips_dir = out_dir / "voice_clips"
    upload_dir = out_dir / "voice_upload"
    dataset_path = out_dir / "voice_dataset.jsonl"
    previous = [
        *clips_dir.glob("*.wav"),
        *upload_dir.glob("mother_ref_*.wav"),
        *upload_dir.glob("mother_ref_*.txt"),
        *(p for p in (dataset_path, upload_dir / "voice_dataset.jsonl") if p.exists()),
    ]
    if previous and not overwrite:
        raise FileExistsError(
            f"{len(previous)} exported files already exist under {out_dir}; "
            "pass --overwrite to replace them."
        )

    fill_missing_overlaps(rows)
    rejected: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    for row in rows:
        reason = _rejection_reason(row, speaker, min_sec, max_sec)
        if reason:
            rejected[reason] += 1
        else:
            kept.append(row)

    ids = Counter(row["segment_id"] for row in kept)
    repeated = sorted(segment_id for segment_id, count in ids.items() if count > 1)
    if repeated:
        raise ValueError(
            f"Duplicate segment_id values across inputs: {repeated[:5]}. "
            "Export pilot and batch files separately with --input and --out-dir."
        )

    wavs: dict[str, Path] = {}
    for audio_dir in audio_dirs:
        if audio_dir.is_dir():
            for path in audio_dir.rglob("*.wav"):
                wavs.setdefault(path.name, path)

    for path in previous:
        path.unlink()
    clips_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []
    for row in kept:
        src = wavs.get(row["source_file"])
        if src is None:
            rejected["audio_not_found"] += 1
            continue
        clip = clips_dir / f"{row['segment_id']}.wav"
        _write_clip(src, clip, row["start"], row["end"])
        quality = assess_wav_quality(clip)
        if quality.get("error") or quality["flags"]:
            clip.unlink()
            rejected["bad_audio_" + "_".join(quality.get("flags") or ["unreadable"])] += 1
            continue
        text = row["text_original"].strip()
        exported.append(
            {
                "segment_id": row["segment_id"],
                "source_file": row["source_file"],
                "speaker": speaker,
                "start": row["start"],
                "end": row["end"],
                "duration_sec": quality["duration_sec"],
                "text_original": text,
                "language": detect_language(text),
                "overlapping": False,
                "verified": True,
                "rms_dbfs": quality["rms_dbfs"],
                "clipping_ratio": quality["clipping_ratio"],
                "clip": f"voice_clips/{clip.name}",
            }
        )

    references = sorted(
        (row for row in exported if row["duration_sec"] >= ref_min_sec),
        key=lambda row: (abs(row["duration_sec"] - IDEAL_REFERENCE_SEC), row["segment_id"]),
    )[:max_refs]
    for idx, row in enumerate(references, start=1):
        name = f"mother_ref_{idx:02d}"
        (upload_dir / f"{name}.wav").write_bytes((out_dir / row["clip"]).read_bytes())
        (upload_dir / f"{name}.txt").write_text(row["text_original"], encoding="utf-8")
        row["reference"] = name

    _write_jsonl(dataset_path, exported)
    _write_jsonl(
        upload_dir / "voice_dataset.jsonl",
        ({k: v for k, v in row.items() if k not in ("source_file", "clip")} for row in exported),
    )
    return {
        "input_segments": len(rows),
        "exported_clips": len(exported),
        "exported_minutes": round(sum(row["duration_sec"] for row in exported) / 60, 2),
        "reference_clips": [
            {"name": r["reference"], "segment_id": r["segment_id"], "duration_sec": r["duration_sec"]}
            for r in references
        ],
        "rejected": dict(rejected),
        "dataset": dataset_path.as_posix(),
        "upload_folder": upload_dir.as_posix(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, action="append", help="Verified JSONL (repeatable).")
    parser.add_argument("--audio-dir", type=Path, action="append", help="WAV folder (repeatable).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated"))
    parser.add_argument("--speaker", default="mother")
    parser.add_argument("--min-sec", type=float, default=2.5)
    parser.add_argument("--max-sec", type=float, default=12.0)
    parser.add_argument("--max-refs", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true", help="Replace a previous export.")
    args = parser.parse_args(argv)

    inputs = args.input or [path for path in DEFAULT_INPUTS if path.exists()]
    try:
        if not inputs:
            raise FileNotFoundError("No *_verified.jsonl found; save one in the Audio Validator first.")
        summary = export_voice_dataset(
            load_rows(inputs),
            args.audio_dir or DEFAULT_AUDIO_DIRS,
            args.out_dir,
            speaker=args.speaker,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            max_refs=args.max_refs,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
