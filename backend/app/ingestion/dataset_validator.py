"""Validate curated JSONL datasets and report quality & voice-duration metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

VALID_MEMORY_TYPES = {"verified", "derived", "uncertain", "generated", "recorded"}
VALID_LANGUAGES = {"ta", "en", "ta-en", "unknown"}


def load_jsonl(path: Path, *, show_progress: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw in tqdm(
        enumerate(lines, start=1),
        total=len(lines),
        desc=f"Reading {path.name}",
        unit="line",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        line = raw.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
    return rows


def validate_segments(
    rows: list[dict[str, Any]],
    *,
    show_progress: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    speakers: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    verified_count = 0

    for idx, row in tqdm(
        enumerate(rows, start=1),
        total=len(rows),
        desc="Validating segments",
        unit="row",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        for field in ("conversation_id", "segment_id", "speaker", "text_original"):
            if not row.get(field):
                errors.append(f"segment #{idx}: missing required field '{field}'")

        start = row.get("start")
        end = row.get("end")
        if start is not None and end is not None and end <= start:
            errors.append(f"segment #{idx}: end ({end}) must be > start ({start})")

        lang = row.get("language", "unknown")
        if lang not in VALID_LANGUAGES:
            errors.append(f"segment #{idx}: invalid language '{lang}'")

        speakers[str(row.get("speaker", "unknown"))] += 1
        languages[str(lang)] += 1
        if row.get("verified") is True:
            verified_count += 1

    return {
        "count": len(rows),
        "verified_count": verified_count,
        "verified_ratio": round(verified_count / len(rows), 3) if rows else 0.0,
        "speakers": dict(speakers),
        "languages": dict(languages),
        "errors": errors,
    }


def validate_memories(
    rows: list[dict[str, Any]],
    *,
    show_progress: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    categories: Counter[str] = Counter()
    memory_types: Counter[str] = Counter()

    for idx, row in tqdm(
        enumerate(rows, start=1),
        total=len(rows),
        desc="Validating memories",
        unit="row",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        for field in ("memory_id", "category", "description", "memory_type"):
            if not row.get(field):
                errors.append(f"memory #{idx}: missing required field '{field}'")
        mtype = row.get("memory_type")
        if mtype and mtype not in VALID_MEMORY_TYPES:
            errors.append(f"memory #{idx}: invalid memory_type '{mtype}'")
        categories[str(row.get("category", "unknown"))] += 1
        memory_types[str(mtype or "unknown")] += 1

    return {
        "count": len(rows),
        "categories": dict(categories),
        "memory_types": dict(memory_types),
        "errors": errors,
    }


def validate_voice_dataset(
    rows: list[dict[str, Any]],
    *,
    show_progress: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    mother_clean_sec = 0.0

    for idx, row in tqdm(
        enumerate(rows, start=1),
        total=len(rows),
        desc="Validating voice dataset",
        unit="row",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        for field in ("source_file", "speaker", "start", "end", "text_original"):
            if row.get(field) is None or row.get(field) == "":
                errors.append(f"voice #{idx}: missing required field '{field}'")
        start = float(row.get("start", 0.0))
        end = float(row.get("end", 0.0))
        if end <= start:
            errors.append(f"voice #{idx}: end ({end}) must be > start ({start})")
            continue
        if row.get("speaker") == "mother" and not row.get("overlapping", False):
            mother_clean_sec += end - start

    return {
        "count": len(rows),
        "mother_clean_seconds": round(mother_clean_sec, 2),
        "mother_clean_minutes": round(mother_clean_sec / 60.0, 2),
        "errors": errors,
    }


def validate_curated_dir(
    curated_dir: Path,
    *,
    show_progress: bool = True,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    targets: list[tuple[str, Path, Any]] = []
    for seg_file in ("speaker_segments.jsonl", "whatsapp_segments.jsonl"):
        path = curated_dir / seg_file
        if path.exists():
            targets.append((seg_file, path, validate_segments))

    mem_path = curated_dir / "memories.jsonl"
    if mem_path.exists():
        targets.append(("memories.jsonl", mem_path, validate_memories))

    voice_path = curated_dir / "voice_dataset.jsonl"
    if voice_path.exists():
        targets.append(("voice_dataset.jsonl", voice_path, validate_voice_dataset))

    with tqdm(
        targets,
        desc="Validating curated datasets",
        unit="file",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for label, path, validator_fn in pbar:
            pbar.set_postfix(file=label, refresh=False)
            rows = load_jsonl(path, show_progress=show_progress)
            report[label] = validator_fn(rows, show_progress=show_progress)

    return report


def main() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Validate curated JSONL datasets.")
    parser.add_argument("--curated-dir", type=Path, default=settings.curated_dir)
    args = parser.parse_args()

    report = validate_curated_dir(args.curated_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
