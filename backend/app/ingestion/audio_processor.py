"""Normalize raw audio files to 16 kHz mono 16-bit PCM WAV using FFmpeg.

Also computes lightweight audio quality metrics (duration, peak, RMS dBFS, clipping ratio)
using only the Python standard library, and can select a pilot subset for Google Colab.
Never modifies original files under data/raw/.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

from tqdm import tqdm

from app.ingestion.inventory import AUDIO_EXTENSIONS


def normalize_audio_file(
    src: Path,
    dst: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return {"source": str(src.as_posix()), "output": str(dst.as_posix()), "status": "skipped"}

    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i",
        str(src),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {
            "source": str(src.as_posix()),
            "output": str(dst.as_posix()),
            "status": "error",
            "detail": proc.stderr.strip()[-500:],
        }
    return {"source": str(src.as_posix()), "output": str(dst.as_posix()), "status": "normalized"}


def assess_wav_quality(wav_path: Path, clip_threshold: int = 32760) -> dict[str, Any]:
    """Compute basic quality metrics on a 16-bit PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()

        if sampwidth != 2 or n_frames == 0:
            return {
                "path": str(wav_path.as_posix()),
                "duration_sec": 0.0,
                "error": f"unsupported sampwidth={sampwidth} or empty file",
            }

        chunk_frames = 16000 * 10
        total_samples = 0
        sum_sq = 0.0
        peak = 0
        clipped = 0

        while True:
            raw = wf.readframes(chunk_frames)
            if not raw:
                break
            count = len(raw) // 2
            samples = struct.unpack(f"<{count}h", raw)
            total_samples += count
            for s in samples:
                a = abs(s)
                if a > peak:
                    peak = a
                if a >= clip_threshold:
                    clipped += 1
                sum_sq += s * s

    rms = math.sqrt(sum_sq / total_samples) if total_samples else 0.0
    rms_dbfs = round(20.0 * math.log10(rms / 32768.0), 2) if rms > 0 else -96.0
    peak_dbfs = round(20.0 * math.log10(peak / 32768.0), 2) if peak > 0 else -96.0
    clipping_ratio = round(clipped / total_samples, 6) if total_samples else 0.0

    return {
        "path": str(wav_path.as_posix()),
        "duration_sec": round(n_frames / sample_rate, 2),
        "sample_rate": sample_rate,
        "channels": channels,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipping_ratio": clipping_ratio,
        "flags": [
            flag
            for flag, cond in (
                ("very_quiet", rms_dbfs < -35.0),
                ("high_clipping", clipping_ratio > 0.005),
            )
            if cond
        ],
    }


def select_pilot_files(
    quality_records: list[dict[str, Any]],
    target_minutes: float,
    pilot_dir: Path,
    *,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Copy a deterministic pilot subset totaling roughly target_minutes into pilot_dir."""
    pilot_dir.mkdir(parents=True, exist_ok=True)
    target_sec = target_minutes * 60.0
    selected: list[dict[str, Any]] = []
    acc_sec = 0.0

    # Prefer clean files without errors/flags first
    ordered = sorted(
        quality_records,
        key=lambda r: (bool(r.get("error")), len(r.get("flags", [])), r.get("path", "")),
    )
    with tqdm(
        total=round(max(target_minutes, 0.0), 2),
        desc="Selecting pilot audio",
        unit="min",
        dynamic_ncols=True,
        disable=not show_progress or target_minutes <= 0,
    ) as pbar:
        for rec in ordered:
            if rec.get("error"):
                continue
            dur = float(rec.get("duration_sec", 0.0))
            if dur <= 0:
                continue
            if acc_sec >= target_sec:
                break
            src = Path(rec["path"])
            dst = pilot_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            selected.append({"source": rec["path"], "pilot_copy": str(dst.as_posix()), "duration_sec": dur})
            acc_sec += dur
            pbar.n = min(pbar.total, round(acc_sec / 60.0, 2))
            pbar.set_postfix(files=len(selected), refresh=False)
            pbar.refresh()

    return selected


def process_directory(
    raw_audio_dir: Path,
    normalized_dir: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    overwrite: bool = False,
    *,
    show_progress: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    norm_results: list[dict[str, Any]] = []
    quality_results: list[dict[str, Any]] = []

    if not raw_audio_dir.exists():
        return norm_results, quality_results

    audio_files = [
        src
        for src in sorted(p for p in raw_audio_dir.rglob("*") if p.is_file())
        if src.suffix.lower() in AUDIO_EXTENSIONS
    ]
    normalized_count = 0
    skipped_count = 0
    error_count = 0

    with tqdm(
        audio_files,
        desc="Normalizing audio",
        unit="file",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for src in pbar:
            rel = src.relative_to(raw_audio_dir).with_suffix(".wav")
            dst = normalized_dir / rel
            res = normalize_audio_file(src, dst, sample_rate=sample_rate, channels=channels, overwrite=overwrite)
            norm_results.append(res)
            status = res["status"]
            if status == "normalized":
                normalized_count += 1
            elif status == "skipped":
                skipped_count += 1
            else:
                error_count += 1
            if status in {"normalized", "skipped"} and dst.exists():
                quality_results.append(assess_wav_quality(dst))
            pbar.set_postfix(
                norm=normalized_count,
                skip=skipped_count,
                err=error_count,
                refresh=False,
            )

    return norm_results, quality_results


def main() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Normalize raw audio to 16 kHz mono PCM WAV.")
    parser.add_argument("--raw-audio", type=Path, default=settings.raw_audio_dir)
    parser.add_argument("--out-dir", type=Path, default=settings.intermediate_dir / "normalized_audio")
    parser.add_argument("--report-dir", type=Path, default=settings.intermediate_dir)
    parser.add_argument("--sample-rate", type=int, default=settings.audio_target_sample_rate)
    parser.add_argument("--channels", type=int, default=settings.audio_target_channels)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pilot-minutes", type=float, default=0.0, help="Copy a pilot subset (e.g. 45) for Colab.")
    args = parser.parse_args()

    norm_results, quality_results = process_directory(
        args.raw_audio,
        args.out_dir,
        sample_rate=args.sample_rate,
        channels=args.channels,
        overwrite=args.overwrite,
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "normalization_report.json").write_text(
        json.dumps(norm_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.report_dir / "audio_quality.json").write_text(
        json.dumps(quality_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.pilot_minutes > 0 and quality_results:
        pilot_dir = args.report_dir / "pilot_audio"
        pilot_manifest = select_pilot_files(quality_results, args.pilot_minutes, pilot_dir)
        (pilot_dir / "pilot_manifest.json").write_text(
            json.dumps(pilot_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Selected {len(pilot_manifest)} pilot files into {pilot_dir}")

    print(f"Processed {len(norm_results)} audio files ({len(quality_results)} quality-checked).")


if __name__ == "__main__":
    main()
