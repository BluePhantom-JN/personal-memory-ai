"""Choose which normalized WAV calls to upload to Kaggle, and stage them in one folder.

Modes:
- all    every WAV in the source folder
- mixed  every unflagged long call, plus unflagged short calls spread evenly over the months

Files are hardlinked by default, so staging takes no extra disk space. A hardlink is the same file
as its source: never edit staged WAVs. The source folders are only read.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any, Iterable

from app.voice.audio_utils import assert_safe_output_path

MANIFEST = "selection_manifest.json"
SUMMARY = "selection_summary.json"
# Read by notebooks/02_batch_transcription.ipynb, so two attached datasets are never mixed.
MARKER = "persona.json"
MIN_DIVERSE_SEC = 60.0
MB = 1_000_000
GB = 1024**3
_CALL_MONTH_RE = re.compile(r"_(\d{4})(\d{2})\d{8}$")


@dataclass(frozen=True)
class Call:
    path: Path
    duration_sec: float
    size_bytes: int
    flags: tuple[str, ...]
    year: str
    month: str  # YYYY-MM
    raw_mp3_bytes: int | None

    @property
    def usable(self) -> bool:
        return not self.flags


def load_calls(source_dir: Path, quality_path: Path, raw_mp3_dir: Path | None = None) -> list[Call]:
    """Read the WAVs directly inside `source_dir` with their measured duration and quality flags."""
    quality = {
        # Two folders may hold calls with the same name, so match the folder too.
        (Path(row["path"]).parent.name, Path(row["path"]).name): row
        for row in json.loads(quality_path.read_text(encoding="utf-8"))
    }
    calls: list[Call] = []
    unmeasured = 0
    for path in sorted(source_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        row = quality.get((source_dir.name, path.name))
        if row is None or row.get("duration_sec") is None:
            unmeasured += 1
            continue
        match = _CALL_MONTH_RE.search(path.stem)
        mp3 = raw_mp3_dir / f"{path.stem}.mp3" if raw_mp3_dir else None
        calls.append(
            Call(
                path=path,
                duration_sec=float(row["duration_sec"]),
                size_bytes=path.stat().st_size,
                flags=tuple(row.get("flags") or ()),
                year=match[1] if match else "unknown",
                month=f"{match[1]}-{match[2]}" if match else "unknown",
                raw_mp3_bytes=mp3.stat().st_size if mp3 and mp3.is_file() else None,
            )
        )
    if unmeasured:
        raise ValueError(
            f"{unmeasured} WAVs in {source_dir} are missing from {quality_path}. "
            "Run `python -m app.ingestion.audio_processor` first."
        )
    if not calls:
        raise ValueError(f"No WAV files directly inside {source_dir}.")
    return calls


def _spread_over_months(pool: Iterable[Call], count: int, rng: random.Random) -> list[Call]:
    """Take one random call per month in turn, until `count` calls are taken or none are left."""
    by_month: dict[str, list[Call]] = defaultdict(list)
    for call in pool:
        by_month[call.month].append(call)
    for calls in by_month.values():
        rng.shuffle(calls)
    months = sorted(by_month)
    # Random order, so a count below the number of months does not favour the earliest ones.
    rng.shuffle(months)
    chosen: list[Call] = []
    while len(chosen) < count and any(by_month.values()):
        for month in months:
            if by_month[month] and len(chosen) < count:
                chosen.append(by_month[month].pop())
    return chosen


def select_mixed(
    calls: list[Call],
    *,
    long_min_minutes: float = 15.0,
    diverse_count: int = 110,
    max_mp3_mb: float = 1.0,
    include_short_wav: int = 0,
    seed: int = 42,
) -> list[tuple[str, Call]]:
    """Return (slice, call) pairs: `long`, then `diverse`, then optional `short_wav`."""
    rng = random.Random(seed)
    long_calls = [c for c in calls if c.usable and c.duration_sec >= long_min_minutes * 60]
    taken = {c.path for c in long_calls}
    if diverse_count and all(c.raw_mp3_bytes is None for c in calls):
        raise ValueError("No raw MP3s matched the WAVs; check --raw-mp3-dir.")
    diverse = _spread_over_months(
        (
            c
            for c in calls
            if c.usable
            and c.path not in taken
            and c.duration_sec >= MIN_DIVERSE_SEC
            and c.raw_mp3_bytes is not None
            and c.raw_mp3_bytes < max_mp3_mb * MB
        ),
        diverse_count,
        rng,
    )
    taken.update(c.path for c in diverse)
    short = _spread_over_months(
        (c for c in calls if c.usable and c.path not in taken and c.size_bytes < MB),
        include_short_wav,
        rng,
    )
    for name, chosen, wanted in (
        ("diverse", diverse, diverse_count),
        ("short_wav", short, include_short_wav),
    ):
        if len(chosen) < wanted:
            print(f"WARNING: only {len(chosen)} of {wanted} {name} calls are available.", file=sys.stderr)
    return [
        *(("long", c) for c in long_calls),
        *(("diverse", c) for c in diverse),
        *(("short_wav", c) for c in short),
    ]


def _previous_files(out_dir: Path) -> list[Path]:
    """Files staged by an earlier run. Anything else in the folder is not ours to delete."""
    manifest = out_dir / MANIFEST
    if not manifest.exists():
        return []
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    return [path for path in (out_dir / item["staged_as"] for item in files) if path.exists()]


def stage(
    selection: list[tuple[str, Call]],
    out_dir: Path,
    *,
    persona: str,
    link_mode: str = "hardlink",
    part_size_gb: float | None = None,
    overwrite: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Link or copy the selected WAVs into `out_dir` and write the manifest and summary."""
    assert_safe_output_path(out_dir, raw_dirs=(Path("./data/raw"),))
    target = out_dir.resolve()
    for source in {call.path.parent.resolve() for _, call in selection}:
        if target == source or source in target.parents or target in source.parents:
            raise ValueError("--out-dir must be separate from the source folder.")

    previous = _previous_files(out_dir)
    if previous and not overwrite:
        raise FileExistsError(
            f"{len(previous)} staged WAVs already exist in {out_dir}; pass --overwrite to replace them."
        )
    foreign = set(out_dir.rglob("*.wav")) - set(previous) if out_dir.exists() else set()
    if foreign:
        raise FileExistsError(
            f"{out_dir} holds {len(foreign)} WAVs that this tool did not stage; they would be uploaded too."
        )
    if part_size_gb is not None and part_size_gb <= 0:
        raise ValueError("--part-size-gb must be positive.")

    files: list[dict[str, Any]] = []
    part, part_bytes = 1, 0
    for slice_name, call in selection:
        folder = ""
        if part_size_gb is not None:
            if part_bytes and part_bytes + call.size_bytes > part_size_gb * GB:
                part, part_bytes = part + 1, 0
            part_bytes += call.size_bytes
            folder = f"part_{part:02d}/"
        files.append(
            {
                "file": call.path.name,
                "staged_as": f"{folder}{call.path.name}",
                "slice": slice_name,
                "year": call.year,
                "duration_sec": round(call.duration_sec, 2),
                "size_bytes": call.size_bytes,
                "flags": list(call.flags),
            }
        )

    details: dict[str, Any] = {"persona": persona} | ({} if seed is None else {"seed": seed})
    for path in previous:
        path.unlink()
        (path.parent / MARKER).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Written first, so an interrupted run can still be cleaned up with --overwrite.
    (out_dir / MANIFEST).write_text(
        json.dumps({**details, "files": files}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for item, (_, call) in zip(files, selection):
        staged = out_dir / item["staged_as"]
        staged.parent.mkdir(parents=True, exist_ok=True)
        (staged.parent / MARKER).write_text(json.dumps({"persona": persona}), encoding="utf-8")
        if link_mode == "hardlink":
            os.link(call.path, staged)
        else:
            shutil.copy2(call.path, staged)

    def totals(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "files": len(items),
            "hours": round(sum(i["duration_sec"] for i in items) / 3600, 2),
            "size_gb": round(sum(i["size_bytes"] for i in items) / GB, 2),
        }

    summary = {
        **details,
        "link_mode": link_mode,
        "total": totals(files),
        "slices": {
            name: totals([i for i in files if i["slice"] == name])
            for name in dict.fromkeys(i["slice"] for i in files)
        },
        "years": dict(sorted(Counter(i["year"] for i in files).items())),
        "flagged_files": sum(bool(i["flags"]) for i in files),
        "parts": part if part_size_gb is not None else 1,
    }
    (out_dir / SUMMARY).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    from app.core.config import get_settings
    from app.core.personas import get_persona_registry

    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--persona", required=True, choices=[p.persona_id for p in get_persona_registry(settings)]
    )
    parser.add_argument("--mode", choices=("all", "mixed"), required=True)
    parser.add_argument("--source-dir", type=Path, required=True, help="Folder holding the normalized WAVs.")
    parser.add_argument("--raw-mp3-dir", type=Path, help="Raw MP3 folder; needed by --mode mixed.")
    parser.add_argument("--quality", type=Path, default=settings.intermediate_dir / "audio_quality.json")
    parser.add_argument("--out-dir", type=Path, help="Default: data/intermediate/kaggle_upload/<persona>.")
    parser.add_argument("--long-min-minutes", type=float, default=15.0)
    parser.add_argument("--diverse-count", type=int, default=110)
    parser.add_argument("--max-mp3-mb", type=float, default=1.0, help="Raw MP3 limit for diverse calls.")
    parser.add_argument("--include-short-wav", type=int, default=0, metavar="N", help="Add N WAVs under 1 MB.")
    parser.add_argument("--part-size-gb", type=float, help="Split into part_01/, part_02/, ...")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--overwrite", action="store_true", help="Replace files staged by an earlier run.")
    args = parser.parse_args(argv)
    if args.mode == "mixed" and args.raw_mp3_dir is None:
        parser.error("--mode mixed needs --raw-mp3-dir.")

    try:
        calls = load_calls(args.source_dir, args.quality, args.raw_mp3_dir)
        if args.mode == "all":
            selection = [("all", call) for call in calls]
        else:
            selection = select_mixed(
                calls,
                long_min_minutes=args.long_min_minutes,
                diverse_count=args.diverse_count,
                max_mp3_mb=args.max_mp3_mb,
                include_short_wav=args.include_short_wav,
                seed=args.seed,
            )
        summary = stage(
            selection,
            args.out_dir or settings.intermediate_dir / "kaggle_upload" / args.persona,
            link_mode=args.link_mode,
            part_size_gb=args.part_size_gb,
            overwrite=args.overwrite,
            persona=args.persona,
            seed=args.seed if args.mode == "mixed" else None,
        )
    except (OSError, ValueError) as exc:
        # An OSError can name a private recording, so report only what went wrong.
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        print(json.dumps({"error": reason}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
