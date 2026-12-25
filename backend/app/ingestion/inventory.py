"""Read-only inventory of raw audio (.mp3, etc.) and text (WhatsApp .txt) files.

Never modifies or moves original files under data/raw/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".opus", ".ogg", ".flac", ".aac"}
TEXT_EXTENSIONS = {".txt", ".json", ".csv"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def probe_audio(path: Path) -> dict[str, Any]:
    """Extract metadata using ffprobe. Returns an error field if ffprobe fails."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return {"error": "ffprobe not found on PATH"}

    if proc.returncode != 0:
        return {"error": f"ffprobe failed (exit {proc.returncode})"}

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": "invalid ffprobe JSON output"}

    audio_stream = next(
        (s for s in payload.get("streams", []) if s.get("codec_type") == "audio"),
        {},
    )
    fmt = payload.get("format", {})
    duration_raw = fmt.get("duration") or audio_stream.get("duration")
    sample_rate_raw = audio_stream.get("sample_rate")
    bit_rate_raw = fmt.get("bit_rate") or audio_stream.get("bit_rate")

    return {
        "duration_sec": round(float(duration_raw), 2) if duration_raw else None,
        "codec": audio_stream.get("codec_name"),
        "sample_rate": int(sample_rate_raw) if sample_rate_raw else None,
        "channels": audio_stream.get("channels"),
        "bit_rate": int(bit_rate_raw) if bit_rate_raw else None,
    }


def inspect_text(path: Path) -> dict[str, Any]:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return {
            "line_count": len(content.splitlines()),
            "char_count": len(content),
        }
    except OSError as exc:
        return {"error": str(exc)}


def build_inventory(
    raw_audio_dir: Path,
    raw_text_dir: Path,
    *,
    show_progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []

    candidates: list[tuple[str, Path]] = []
    for kind, root, allowed_exts in (
        ("audio", raw_audio_dir, AUDIO_EXTENSIONS),
        ("text", raw_text_dir, TEXT_EXTENSIONS),
    ):
        if not root.exists():
            continue
        for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
            if file_path.name == ".gitkeep":
                continue
            if file_path.suffix.lower() not in allowed_exts:
                continue
            candidates.append((kind, file_path))

    audio_count = 0
    text_count = 0
    with tqdm(
        candidates,
        desc="Inventorying raw files",
        unit="file",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for kind, file_path in pbar:
            ext = file_path.suffix.lower()
            file_hash = sha256_file(file_path)
            rel_path = str(file_path.as_posix())
            is_duplicate = file_hash in seen_hashes
            if is_duplicate:
                duplicates.append({"file": rel_path, "duplicate_of": seen_hashes[file_hash]})
            else:
                seen_hashes[file_hash] = rel_path

            record: dict[str, Any] = {
                "kind": kind,
                "path": rel_path,
                "filename": file_path.name,
                "extension": ext,
                "size_bytes": file_path.stat().st_size,
                "sha256": file_hash,
                "is_duplicate": is_duplicate,
            }
            if kind == "audio":
                record["metadata"] = probe_audio(file_path)
                audio_count += 1
            else:
                record["metadata"] = inspect_text(file_path)
                text_count += 1

            records.append(record)
            pbar.set_postfix(
                audio=audio_count,
                text=text_count,
                dupes=len(duplicates),
                refresh=False,
            )

    audio_records = [r for r in records if r["kind"] == "audio"]
    text_records = [r for r in records if r["kind"] == "text"]
    total_duration_sec = sum(
        (r["metadata"].get("duration_sec") or 0.0)
        for r in audio_records
        if not r["is_duplicate"]
    )
    corrupt_audio = [r["path"] for r in audio_records if r["metadata"].get("error")]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "audio_file_count": len(audio_records),
        "text_file_count": len(text_records),
        "duplicate_count": len(duplicates),
        "duplicates": duplicates,
        "unique_audio_duration_sec": round(total_duration_sec, 2),
        "unique_audio_duration_hours": round(total_duration_sec / 3600.0, 2),
        "audio_extensions": dict(Counter(r["extension"] for r in audio_records)),
        "text_extensions": dict(Counter(r["extension"] for r in text_records)),
        "corrupt_or_unreadable_audio": corrupt_audio,
    }
    return records, summary


def main() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build read-only inventory of raw Mother AI data.")
    parser.add_argument("--raw-audio", type=Path, default=settings.raw_audio_dir)
    parser.add_argument("--raw-text", type=Path, default=settings.raw_text_dir)
    parser.add_argument("--out-dir", type=Path, default=settings.intermediate_dir)
    args = parser.parse_args()

    records, summary = build_inventory(args.raw_audio, args.raw_text)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inv_path = args.out_dir / "inventory.json"
    sum_path = args.out_dir / "inventory_summary.json"
    inv_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Inventory saved: {summary['audio_file_count']} audio "
        f"({summary['unique_audio_duration_hours']} unique hrs), "
        f"{summary['text_file_count']} text, {summary['duplicate_count']} duplicates."
    )


if __name__ == "__main__":
    main()
