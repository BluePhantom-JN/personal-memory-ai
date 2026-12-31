"""Local Audio Validator web app for Phase 1 post-Kaggle/Colab verification.

Two steps, for both the pilot and the full batch:
1. Speakers: confirm who SPEAKER_00 / SPEAKER_01 are, one recording at a time. Voice pitch
   pre-fills a guess; nothing is saved until you confirm it.
2. Text: listen to each clip in conversation order, correct `text_original`, and accept it.

Work is ordered so recordings with the most voice-cloning audio come first. Reviews are saved to
`*_verified.jsonl`; the downloaded ASR file is never modified.

Strictly binds to 127.0.0.1 for single-user privacy.
Run from repo root:
    python tools/audio_validator/app.py
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import io
import json
import os
import shutil
from pathlib import Path
import sys
import threading
import time
from typing import Any
import wave

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_INTERMEDIATE = REPO_ROOT / "data" / "intermediate"
DEFAULT_AUDIO_DIRS = [
    DEFAULT_INTERMEDIATE / "pilot_audio",
    DEFAULT_INTERMEDIATE / "normalized_audio",
]
DEFAULT_SPEAKERS = ["mother", "son"]
VOICE_SPEAKER = "mother"

# Same limits as backend/app/voice/dataset_exporter.py, so "voice clips" here are what it exports.
VOICE_MIN_SEC = 2.5
VOICE_MAX_SEC = 12.0
OVERLAP_TOLERANCE_SEC = 0.05
# Shorter turns are mostly "mm" / "ok" and rarely worth transcribing.
SPEECH_MIN_SEC = 1.0
# "Main" clips: long voice clips whose ASR draft has a normal amount of text for their length.
MAIN_MIN_SEC = 5.0
MAIN_CHARS_PER_SEC = (5.0, 20.0)
QUEUES = ("main", "voice", "speech", "all")

REVIEW_FIELDS = ("speaker", "text_original", "verified", "rejected")

# Pitch guess. Boundaries were read off the hand-labelled pilot calls.
PITCH_SPLIT_HZ = 230.0
PITCH_MIN_GAP_HZ = 40.0
PITCH_SINGLE_HIGH_HZ = 250.0
PITCH_SINGLE_LOW_HZ = 200.0
PITCH_MIN_FRAMES = 40


class AddSpeakerRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)


class MappingRequest(BaseModel):
    source_file: str
    mapping: dict[str, str]
    apply_to_segments: bool = True


class SegmentUpdateRequest(BaseModel):
    segment_id: str
    speaker: str | None = None
    text_original: str | None = None
    verified: bool | None = None
    rejected: bool | None = None


class BatchSegmentUpdateRequest(BaseModel):
    updates: list[SegmentUpdateRequest] = Field(..., min_length=1, max_length=5000)


class BulkFillDraftsRequest(BaseModel):
    source_file: str | None = None
    field: str = Field(default="indic_text", pattern="^(indic_text|whisper_text)$")


class SelectJsonlRequest(BaseModel):
    path: str


BatchSegmentUpdateRequest.model_rebuild(_types_namespace=globals())
BulkFillDraftsRequest.model_rebuild(_types_namespace=globals())


def _safe_resolve_under(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path outside allowed directory") from exc
    return resolved_target


def _rel_repo_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT).as_posix())
    except ValueError:
        return str(path.as_posix())


def _serialize_row(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False)


def load_jsonl(path: Path, *, show_progress: bool = False) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for raw in tqdm(
        lines,
        desc=f"Loading {path.name}",
        unit="line",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        line = raw.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [_serialize_row(row) for row in rows]
    write_jsonl_lines(path, lines)


def write_jsonl_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = ("\n".join(lines) + "\n") if lines else ""
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows: antivirus or an editor briefly holds the file
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))


def _iter_wav_files(directory: Path) -> list[Path]:
    wavs: list[Path] = []
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                subdirs: list[Path] = []
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".wav"):
                        wavs.append(Path(entry.path))
                stack.extend(subdirs)
        except OSError:
            continue
    wavs.sort()
    return wavs


def discover_audio_files(
    audio_dirs: list[Path],
    *,
    show_progress: bool = False,
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    wavs: list[Path] = []
    for directory in audio_dirs:
        if directory.exists():
            wavs.extend(_iter_wav_files(directory))
    for wav in tqdm(
        wavs,
        desc="Indexing audio files",
        unit="file",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        found.setdefault(wav.name, wav)
    return found


def _is_under(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve())


def discover_jsonl_files(base_dir: Path) -> list[str]:
    if not base_dir.exists():
        return []
    results: list[str] = []
    for p in sorted(base_dir.rglob("*.jsonl")):
        if p.name in {"run_metrics.jsonl", "batch_metrics.jsonl"}:
            continue
        results.append(_rel_repo_path(p))
    return results


def slice_wav_bytes(wav_path: Path, start: float, end: float, pad: float = 0.0) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()

        s_frame = max(0, int((start - pad) * sr))
        e_frame = min(n_frames, int((end + pad) * sr))
        if e_frame <= s_frame:
            s_frame = min(max(0, n_frames - 1), s_frame)
            e_frame = n_frames

        wf.setpos(s_frame)
        frames = wf.readframes(max(0, e_frame - s_frame))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(sampwidth)
        out.setframerate(sr)
        out.writeframes(frames)
    return buf.getvalue()


def compute_overlaps(rows: list[dict[str, Any]]) -> list[bool]:
    """Overlap flag per row; computed from the other speaker's turns when the ASR file lacks it."""
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_file[row.get("source_file", "")].append(row)
    flags: list[bool] = []
    for row in rows:
        if row.get("overlapping") is not None:
            flags.append(bool(row["overlapping"]))
            continue
        start, end = _span(row)
        flags.append(any(
            other.get("speaker_raw") != row.get("speaker_raw")
            and min(end, _span(other)[1]) - max(start, _span(other)[0]) > OVERLAP_TOLERANCE_SEC
            for other in by_file[row.get("source_file", "")]
        ))
    return flags


def _span(row: dict[str, Any]) -> tuple[float, float]:
    return float(row.get("start") or 0.0), float(row.get("end") or 0.0)


def _duration(row: dict[str, Any]) -> float:
    start, end = _span(row)
    return max(0.0, end - start)


def pitch_values(wav_path: Path, spans: list[tuple[float, float]]) -> list[float]:
    """Pitch in Hz of every voiced 40 ms frame in the spans. Empty if numpy or 16-bit audio is missing."""
    try:
        import numpy as np
    except ImportError:
        return []
    values: list[float] = []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr, channels = wf.getframerate(), wf.getnchannels()
            if wf.getsampwidth() != 2:
                return []
            size, hop = int(0.04 * sr), int(0.02 * sr)
            window = np.hanning(size)
            window_ac = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * size)) ** 2)[:size]
            window_ac = window_ac / window_ac[0] + 1e-3
            lo, hi = int(sr / 400), int(sr / 75)
            for start, end in spans:
                wf.setpos(min(wf.getnframes(), int(start * sr)))
                raw = np.frombuffer(wf.readframes(int((end - start) * sr)), dtype="<i2")
                audio = raw[::channels] / 32768.0
                if len(audio) < size:
                    continue
                frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::hop]
                frames = frames - frames.mean(axis=1, keepdims=True)
                energy = (frames ** 2).mean(axis=1)
                frames = frames[energy > max(1e-6, 0.15 * np.percentile(energy, 95))] * window
                if not len(frames):
                    continue
                ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * size)) ** 2)[:, :size]
                ac = ac / (ac[:, :1] + 1e-12) / window_ac
                band = ac[:, lo:hi]
                voiced = band.max(axis=1) > 0.5
                values.extend((sr / (band.argmax(axis=1)[voiced] + lo)).tolist())
    except (OSError, EOFError, wave.Error):
        return []
    return values


def guess_speakers(
    pitch: dict[str, float | None], higher: str = "mother", lower: str = "son"
) -> dict[str, dict[str, Any]]:
    """Name each raw speaker from its median pitch. `confident` means clear-cut."""
    known = {raw: hz for raw, hz in pitch.items() if hz is not None}
    if len(pitch) == 2 and len(known) == 2:
        low, high = sorted(known, key=lambda raw: known[raw])
        confident = (
            known[high] - known[low] >= PITCH_MIN_GAP_HZ
            and known[low] < PITCH_SPLIT_HZ <= known[high]
        )
        return {
            high: {"speaker": higher, "confident": confident, "hz": round(known[high])},
            low: {"speaker": lower, "confident": confident, "hz": round(known[low])},
        }
    return {
        raw: {
            "speaker": higher if hz >= PITCH_SPLIT_HZ else lower,
            "confident": len(pitch) == 1
            and (hz >= PITCH_SINGLE_HIGH_HZ or hz <= PITCH_SINGLE_LOW_HZ),
            "hz": round(hz),
        }
        for raw, hz in known.items()
    }


class _ClipCache:
    """Bounded in-memory LRU cache for sliced WAV clip bytes."""

    def __init__(self, max_items: int = 128, max_bytes: int = 24 * 1024 * 1024) -> None:
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._total_bytes = 0

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
            return val

    def put(self, key: tuple[Any, ...], data: bytes) -> None:
        size = len(data)
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes -= len(old)
            while self._entries and (
                len(self._entries) >= self.max_items or self._total_bytes + size > self.max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= len(evicted)
            self._entries[key] = data
            self._total_bytes += size

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


def _sample_score(row: dict[str, Any]) -> tuple[int, int, float, float]:
    start = float(row.get("start") or 0.0)
    end = float(row.get("end") or 0.0)
    dur = max(0.0, end - start)
    non_overlap = 1 if not row.get("overlapping", False) else 0
    has_text = 1 if (
        (row.get("text_original") or "").strip()
        or (row.get("indic_text") or "").strip()
        or (row.get("whisper_text") or "").strip()
    ) else 0
    ideal_band = 1 if 1.2 <= dur <= 6.5 else 0
    # Prefer non-overlapping, text-bearing turns closest to ~3.2s
    return (non_overlap, has_text, float(ideal_band), -abs(dur - 3.2))


def _row_preview_text(row: dict[str, Any]) -> str:
    text = (
        (row.get("text_original") or "").strip()
        or (row.get("indic_text") or "").strip()
        or (row.get("whisper_text") or "").strip()
    )
    return text[:90]


class ValidatorState:
    def __init__(
        self,
        jsonl_path: Path | None,
        audio_dirs: list[Path],
        *,
        voice_speaker: str = VOICE_SPEAKER,
        default_speakers: list[str] | None = None,
        dataset_dir: Path | None = None,
        hidden_dirs: list[Path] | None = None,
        show_progress: bool = False,
    ) -> None:
        """`dataset_dir` limits which ASR files can be opened; `hidden_dirs` belong to other personas."""
        self.voice_speaker = voice_speaker
        self.default_speakers = list(default_speakers or DEFAULT_SPEAKERS)
        self.dataset_dir = dataset_dir
        self.hidden_dirs = hidden_dirs or []
        self.audio_dirs = audio_dirs
        self.show_progress = show_progress
        self._lock = threading.RLock()
        self.audio_map: dict[str, Path] = {}
        self.jsonl_path = self._source_for(self._pick_default_jsonl(jsonl_path))
        self.meta_dir = self.jsonl_path.parent if self.jsonl_path else (dataset_dir or DEFAULT_INTERMEDIATE / "pilot_outputs")
        self.out_path = self._derive_out_path(self.jsonl_path)
        self.rows: list[dict[str, Any]] = []
        self._row_lines: list[str] = []
        self._index_by_id: dict[str, int] = {}
        self._indices_by_file: dict[str, list[int]] = {}
        self._overlaps: list[bool] = []
        self._pitch_cache: dict[tuple[str, str], float | None] = {}
        self._backup_before_save = False
        self.warning = ""
        self._verified_count: int = 0
        self.speakers: list[str] = list(self.default_speakers)
        self.mappings: dict[str, dict[str, str]] = {}
        self.available_jsonls: list[str] = []
        self.clip_cache = _ClipCache()
        self.reload()

    def can_open(self, path: Path) -> bool:
        """False for another persona's files: their speakers would get this persona's names."""
        if self.dataset_dir is not None and not _is_under(path, self.dataset_dir):
            return False
        return not any(_is_under(path, folder) for folder in self.hidden_dirs)

    def discover(self) -> list[str]:
        return [
            rel
            for rel in discover_jsonl_files(self.dataset_dir or DEFAULT_INTERMEDIATE)
            if self.can_open(REPO_ROOT / rel)
        ]

    def _pick_default_jsonl(self, explicit: Path | None) -> Path | None:
        if explicit is not None:
            return explicit
        candidates = [] if self.dataset_dir else [
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_verified.jsonl",
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_comparison.jsonl",
            DEFAULT_INTERMEDIATE / "transcripts" / "batch_transcripts_verified.jsonl",
            DEFAULT_INTERMEDIATE / "transcripts" / "batch_transcripts.jsonl",
        ]
        for c in candidates:
            if c.exists():
                return c
        discovered = self.discover()
        return (REPO_ROOT / discovered[0]) if discovered else None

    @staticmethod
    def _derive_out_path(jsonl_path: Path | None) -> Path:
        if jsonl_path is None:
            return DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_verified.jsonl"
        if jsonl_path.name.endswith("_verified.jsonl"):
            return jsonl_path
        stem = jsonl_path.stem.replace("_comparison", "")
        return jsonl_path.with_name(f"{stem}_verified.jsonl")

    @staticmethod
    def _source_for(path: Path | None) -> Path | None:
        """Map a `*_verified.jsonl` back to the ASR file it was reviewed from, if that still exists."""
        if path is None or not path.name.endswith("_verified.jsonl"):
            return path
        stem = path.name[: -len("_verified.jsonl")]
        for name in (f"{stem}_comparison.jsonl", f"{stem}.jsonl"):
            if path.with_name(name).exists():
                return path.with_name(name)
        return path

    def _load_rows(self) -> list[dict[str, Any]]:
        """Load the ASR rows and lay earlier reviews on top, so re-opening never loses work.

        This also lets a batch file that has grown since the last session be dropped in place.
        """
        self.warning = ""
        self._backup_before_save = False
        if not self.jsonl_path or not self.jsonl_path.exists():
            return []
        rows = load_jsonl(self.jsonl_path, show_progress=self.show_progress)
        if self.out_path == self.jsonl_path or not self.out_path.exists():
            return rows
        reviewed = {str(r.get("segment_id")): r for r in load_jsonl(self.out_path)}
        for row in rows:
            old = reviewed.get(str(row.get("segment_id")))
            if old is None or any(old.get(k) != row.get(k) for k in ("source_file", "start", "end")):
                continue
            for field in REVIEW_FIELDS:
                if field in old:
                    row[field] = old[field]
            del reviewed[str(row.get("segment_id"))]
        lost = sum(1 for r in reviewed.values() if r.get("verified") or r.get("rejected"))
        if lost:
            self._backup_before_save = True
            self.warning = (
                f"{lost} reviewed clips in {self.out_path.name} do not match the current "
                f"{self.jsonl_path.name}. A backup is kept before the first save."
            )
        return rows

    @property
    def speakers_file(self) -> Path:
        return self.meta_dir / "speakers.json"

    @property
    def mappings_file(self) -> Path:
        return self.meta_dir / "speaker_mappings.json"

    def _rebuild_indices(self) -> None:
        self._row_lines = [_serialize_row(r) for r in self.rows]
        self._index_by_id = {}
        self._indices_by_file = defaultdict(list)
        self._overlaps = compute_overlaps(self.rows)
        self._pitch_cache = {}
        verified_count = 0
        for idx, row in enumerate(self.rows):
            seg_id = row.get("segment_id")
            if seg_id is not None:
                self._index_by_id[str(seg_id)] = idx
            if row.get("source_file"):
                self._indices_by_file[row["source_file"]].append(idx)
            if row.get("verified"):
                verified_count += 1
        self._verified_count = verified_count

    def reload(self) -> None:
        with self._lock:
            self.audio_map = discover_audio_files(
                self.audio_dirs, show_progress=self.show_progress
            )
            self.available_jsonls = self.discover()
            self.clip_cache.clear()
            if self.jsonl_path and self.jsonl_path.exists():
                self.meta_dir = self.jsonl_path.parent
                self.out_path = self._derive_out_path(self.jsonl_path)
            self.rows = self._load_rows()
            self._rebuild_indices()

            if self.speakers_file.exists():
                saved = json.loads(self.speakers_file.read_text(encoding="utf-8"))
                if isinstance(saved, list):
                    merged = list(self.default_speakers)
                    for name in saved:
                        s = str(name).strip()
                        if s and s not in merged:
                            merged.append(s)
                    self.speakers = merged
            else:
                self.speakers = list(self.default_speakers)

            # Include any speaker names already present in rows
            for r in self.rows:
                sp = str(r.get("speaker", "")).strip()
                if sp and sp not in self.speakers:
                    self.speakers.append(sp)

            if self.mappings_file.exists():
                data = json.loads(self.mappings_file.read_text(encoding="utf-8"))
                self.mappings = data if isinstance(data, dict) else {}
            else:
                self.mappings = {}

    def save_speakers(self) -> None:
        with self._lock:
            self.meta_dir.mkdir(parents=True, exist_ok=True)
            self.speakers_file.write_text(json.dumps(self.speakers, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_mappings(self) -> None:
        with self._lock:
            self.meta_dir.mkdir(parents=True, exist_ok=True)
            self.mappings_file.write_text(json.dumps(self.mappings, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_rows(self) -> None:
        with self._lock:
            if self._backup_before_save and self.out_path.exists():
                stamp = time.strftime("%Y%m%d-%H%M%S")
                shutil.copy2(self.out_path, self.out_path.with_name(f"{self.out_path.name}.{stamp}.bak"))
            self._backup_before_save = False
            write_jsonl_lines(self.out_path, self._row_lines)

    def ensure_speaker(self, name: str) -> str:
        with self._lock:
            cleaned = name.strip()
            if cleaned and cleaned not in self.speakers:
                self.speakers.append(cleaned)
                self.save_speakers()
            return cleaned

    def switch_jsonl(self, path: Path) -> None:
        with self._lock:
            self.jsonl_path = self._source_for(path)
            self.reload()

    def _apply_patch_locked(self, patch: SegmentUpdateRequest) -> tuple[dict[str, Any], bool]:
        idx = self._index_by_id.get(patch.segment_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Segment not found: {patch.segment_id}")

        row = self.rows[idx]
        changed = False

        if patch.speaker is not None:
            new_speaker = self.ensure_speaker(patch.speaker) if patch.speaker.strip() else ""
            if (row.get("speaker") or "") != new_speaker:
                row["speaker"] = new_speaker
                changed = True

        if patch.text_original is not None:
            if (row.get("text_original") or "") != patch.text_original:
                row["text_original"] = patch.text_original
                changed = True

        if patch.verified is not None:
            new_verified = bool(patch.verified)
            old_verified = bool(row.get("verified"))
            if old_verified != new_verified:
                row["verified"] = new_verified
                self._verified_count += 1 if new_verified else -1
                changed = True

        if patch.rejected is not None and bool(row.get("rejected")) != patch.rejected:
            row["rejected"] = patch.rejected
            changed = True
            if patch.rejected and row.get("verified"):
                row["verified"] = False
                self._verified_count -= 1

        if changed:
            self._row_lines[idx] = _serialize_row(row)

        return row, changed

    def apply_mapping(self, source_file: str, mapping: dict[str, str], apply_to_segments: bool) -> dict[str, Any]:
        """Name the raw speakers of one recording. Clips whose speaker was changed by hand are kept."""
        with self._lock:
            old_map = self.mappings.get(source_file, {})
            clean_map: dict[str, str] = {}
            for raw, assigned in mapping.items():
                name = self.ensure_speaker(assigned)
                if raw.strip() and name:
                    clean_map[raw.strip()] = name
            self.mappings[source_file] = clean_map

            updated = kept = 0
            if apply_to_segments:
                for idx in self._indices_by_file.get(source_file, []):
                    row = self.rows[idx]
                    raw = row.get("speaker_raw", "")
                    current = row.get("speaker") or ""
                    target = clean_map.get(raw, "")
                    if not target and not (current and current == old_map.get(raw)):
                        continue
                    if current and current not in (target, old_map.get(raw)):
                        kept += 1
                        continue
                    if current != target:
                        row["speaker"] = target
                        self._row_lines[idx] = _serialize_row(row)
                        updated += 1
            return {"mapping": clean_map, "updated": updated, "kept": kept}

    # --- Review queues -------------------------------------------------------------------------

    def _in_queue(self, idx: int, queue: str) -> bool:
        row = self.rows[idx]
        if queue == "all":
            return True
        duration = _duration(row)
        if queue == "speech":
            return duration >= SPEECH_MIN_SEC and not self._overlaps[idx]
        if (row.get("speaker") or "") != self.voice_speaker or not self._is_voice_length(idx):
            return False
        return queue == "voice" or (duration >= MAIN_MIN_SEC and self._has_normal_draft(row))

    @staticmethod
    def _has_normal_draft(row: dict[str, Any]) -> bool:
        """Uses the ASR draft, not the reviewed text, so editing a clip never moves it out of the queue."""
        draft = (row.get("indic_text") or "").strip() or (row.get("whisper_text") or "").strip()
        low, high = MAIN_CHARS_PER_SEC
        return low <= len("".join(draft.split())) / _duration(row) <= high

    def _is_voice_length(self, idx: int) -> bool:
        return not self._overlaps[idx] and VOICE_MIN_SEC <= _duration(self.rows[idx]) <= VOICE_MAX_SEC

    def _is_mapped(self, source_file: str) -> bool:
        mapped = self.mappings.get(source_file, {})
        raws = {self.rows[i].get("speaker_raw") for i in self._indices_by_file[source_file]} - {None, ""}
        return all(mapped.get(raw) for raw in raws)

    def overview(self) -> dict[str, Any]:
        with self._lock:
            queues = {q: {"todo": 0, "done": 0, "todo_sec": 0.0, "done_sec": 0.0} for q in QUEUES}
            rejected = 0
            for idx, row in enumerate(self.rows):
                if row.get("rejected"):
                    rejected += 1
                    continue
                key = "done" if row.get("verified") else "todo"
                for name, stats in queues.items():
                    if self._in_queue(idx, name):
                        stats[key] += 1
                        stats[f"{key}_sec"] += _duration(row)
            speakers = {"todo": 0, "done": 0, "todo_without_voice": 0}
            for source_file, indices in self._indices_by_file.items():
                if self._is_mapped(source_file):
                    speakers["done"] += 1
                elif any(self._is_voice_length(i) for i in indices):
                    speakers["todo"] += 1
                else:
                    speakers["todo_without_voice"] += 1
            return {
                "dataset": _rel_repo_path(self.jsonl_path) if self.jsonl_path else None,
                "out_path": _rel_repo_path(self.out_path),
                "datasets": self.list_datasets(),
                "speakers": list(self.speakers),
                "voice_speaker": self.voice_speaker,
                "total": len(self.rows),
                "verified": self._verified_count,
                "rejected": rejected,
                "queues": queues,
                "recordings": speakers,
                "missing_audio": [f for f in self._indices_by_file if f not in self.audio_map],
                "warning": self.warning,
            }

    def list_datasets(self) -> list[dict[str, str]]:
        labels = {"pilot_asr_comparison.jsonl": "Pilot", "batch_transcripts.jsonl": "Batch"}
        found: dict[str, dict[str, str]] = {}
        paths = [REPO_ROOT / p for p in self.discover()]
        if self.jsonl_path:
            paths.append(self.jsonl_path)
        for path in paths:
            source = self._source_for(path) or path
            rel = _rel_repo_path(source)
            name = source.name.replace("_verified", "")
            label = labels.get(name) or labels.get(name.replace(".jsonl", "_comparison.jsonl")) or source.stem
            found[rel] = {"path": rel, "label": label}
        return list(found.values())

    def _raw_speaker_info(self, source_file: str) -> list[dict[str, Any]]:
        by_raw: dict[str, list[int]] = defaultdict(list)
        for idx in self._indices_by_file[source_file]:
            raw = (self.rows[idx].get("speaker_raw") or "").strip()
            if raw:
                by_raw[raw].append(idx)

        wav_path = self.audio_map.get(source_file)
        best: dict[str, list[dict[str, Any]]] = {}
        for raw, indices in by_raw.items():
            ranked = sorted(
                indices,
                key=lambda i: _sample_score({**self.rows[i], "overlapping": self._overlaps[i]}),
                reverse=True,
            )
            best[raw] = [self.rows[i] for i in ranked[:6]]
            key = (source_file, raw)
            if key not in self._pitch_cache:
                values = sorted(pitch_values(
                    wav_path,
                    [(s, min(e, s + 8.0)) for s, e in map(_span, best[raw])],
                )) if wav_path else []
                self._pitch_cache[key] = (
                    values[len(values) // 2] if len(values) >= PITCH_MIN_FRAMES else None
                )

        guesses = guess_speakers(
            {raw: self._pitch_cache[(source_file, raw)] for raw in by_raw}, *self.default_speakers[:2]
        )
        mapped = self.mappings.get(source_file, {})
        info = []
        for raw in sorted(by_raw):
            labels = [self.rows[i].get("speaker") for i in by_raw[raw] if self.rows[i].get("speaker")]
            guess = guesses.get(raw)
            if labels and not mapped.get(raw):
                top = max(sorted(set(labels)), key=labels.count)
                guess = {"speaker": top, "confident": True, "labelled": labels.count(top)}
            info.append({
                "raw": raw,
                "clips": len(by_raw[raw]),
                "seconds": round(sum(_duration(self.rows[i]) for i in by_raw[raw]), 1),
                "mapped": mapped.get(raw, ""),
                "guess": guess,
                "samples": [
                    {"start": _span(r)[0], "end": min(_span(r)[1], _span(r)[0] + 6.0), "text": _row_preview_text(r)}
                    for r in best[raw][:3]
                ],
            })
        return info

    def speaker_queue(self, status: str, offset: int, limit: int) -> dict[str, Any]:
        """Recordings to name, most voice-cloning audio first."""
        with self._lock:
            ranked = []
            for source_file, indices in self._indices_by_file.items():
                voice_sec = sum(_duration(self.rows[i]) for i in indices if self._is_voice_length(i))
                bucket = "done" if self._is_mapped(source_file) else ("todo" if voice_sec else "low")
                if bucket == status:
                    ranked.append((source_file not in self.audio_map, -voice_sec, source_file))
            ranked.sort()
            page = [
                {
                    "source_file": source_file,
                    "voice_sec": round(-neg_sec, 1),
                    "has_audio": not missing,
                    "speakers": self._raw_speaker_info(source_file),
                }
                for missing, neg_sec, source_file in ranked[offset:offset + limit]
            ]
            return {"total": len(ranked), "items": page}

    def recordings(self, queue: str) -> list[dict[str, Any]]:
        with self._lock:
            result = []
            for source_file, indices in self._indices_by_file.items():
                members = [i for i in indices if self._in_queue(i, queue) and not self.rows[i].get("rejected")]
                if not members:
                    continue
                todo = [i for i in members if not self.rows[i].get("verified")]
                result.append({
                    "source_file": source_file,
                    "todo": len(todo),
                    "done": len(members) - len(todo),
                    "todo_sec": round(sum(_duration(self.rows[i]) for i in todo), 1),
                    "has_audio": source_file in self.audio_map,
                })
            result.sort(key=lambda r: (not r["todo"], not r["has_audio"], -r["todo_sec"], r["source_file"]))
            return result

    def recording(self, source_file: str) -> dict[str, Any]:
        with self._lock:
            indices = self._indices_by_file.get(source_file)
            if not indices:
                raise HTTPException(status_code=404, detail=f"Recording not found: {source_file}")
            segments = [
                {
                    **self.rows[i],
                    "overlapping": self._overlaps[i],
                    "queues": [q for q in QUEUES if self._in_queue(i, q)],
                }
                for i in sorted(indices, key=lambda i: _span(self.rows[i]))
            ]
            return {
                "source_file": source_file,
                "has_audio": source_file in self.audio_map,
                "mapping": self.mappings.get(source_file, {}),
                "segments": segments,
            }

    def update_segment(self, patch: SegmentUpdateRequest) -> dict[str, Any]:
        with self._lock:
            row, changed = self._apply_patch_locked(patch)
            if changed:
                self.save_rows()
            source_file = row.get("source_file", "")
            file_total = 0
            file_verified = 0
            if source_file:
                for item in self.rows:
                    if item.get("source_file") == source_file:
                        file_total += 1
                        if item.get("verified"):
                            file_verified += 1
            return {
                "segment": row,
                "speakers": list(self.speakers),
                "verified_count": self._verified_count,
                "file_total": file_total,
                "file_verified_count": file_verified,
            }

    def update_segments_batch(self, patches: list[SegmentUpdateRequest]) -> dict[str, Any]:
        with self._lock:
            changed_any = False
            updated_count = 0
            updated_segments: list[dict[str, Any]] = []
            for patch in patches:
                row, changed = self._apply_patch_locked(patch)
                if changed:
                    changed_any = True
                    updated_count += 1
                updated_segments.append(row)
            if changed_any:
                self.save_rows()
            return {
                "updated_count": updated_count,
                "verified_count": self._verified_count,
                "speakers": list(self.speakers),
                "segments": updated_segments,
            }

    def bulk_fill_drafts(self, source_file: str | None, field: str) -> dict[str, Any]:
        with self._lock:
            updated_count = 0
            for idx, row in enumerate(self.rows):
                if source_file and row.get("source_file") != source_file:
                    continue
                if row.get("verified"):
                    continue
                if (row.get("text_original") or "").strip():
                    continue
                candidate = (row.get(field) or "").strip()
                if not candidate:
                    continue
                row["text_original"] = candidate
                self._row_lines[idx] = _serialize_row(row)
                updated_count += 1
            if updated_count > 0:
                self.save_rows()
            return {
                "updated_count": updated_count,
                "verified_count": self._verified_count,
                "field": field,
                "source_file": source_file,
            }

    def build_summaries(self) -> tuple[list[str], dict[str, list[str]], list[dict[str, Any]]]:
        """Aggregate per-file metadata, raw speakers, and top sample clips in a single O(N) pass."""
        per_file: dict[str, dict[str, Any]] = {}
        raw_speakers_set: dict[str, set[str]] = defaultdict(set)
        sample_candidates: dict[tuple[str, str], list[tuple[tuple[int, int, float, float], dict[str, Any]]]] = defaultdict(list)

        for row in self.rows:
            source_file = row.get("source_file", "")
            if not source_file:
                continue
            entry = per_file.get(source_file)
            if entry is None:
                entry = {
                    "source_file": source_file,
                    "total": 0,
                    "verified": 0,
                    "speaker_assigned": 0,
                    "has_audio": source_file in self.audio_map,
                }
                per_file[source_file] = entry

            entry["total"] += 1
            if row.get("verified"):
                entry["verified"] += 1
            if (row.get("speaker") or "").strip():
                entry["speaker_assigned"] += 1

            raw_spk = (row.get("speaker_raw") or "").strip()
            if raw_spk:
                raw_speakers_set[source_file].add(raw_spk)
                score = _sample_score(row)
                start = float(row.get("start") or 0.0)
                end = float(row.get("end") or 0.0)
                sample_info = {
                    "segment_id": row.get("segment_id", ""),
                    "start": start,
                    "end": round(min(end, start + 6.0), 2) if end > start else end,
                    "full_end": end,
                    "preview": _row_preview_text(row),
                }
                cands = sample_candidates[(source_file, raw_spk)]
                cands.append((score, sample_info))

        files = sorted(per_file.keys())
        raw_speakers_by_file: dict[str, list[str]] = {}
        file_summaries: list[dict[str, Any]] = []

        for f in files:
            raws = sorted(raw_speakers_set.get(f, set()))
            raw_speakers_by_file[f] = raws
            mapped = self.mappings.get(f, {})
            samples: dict[str, list[dict[str, Any]]] = {}
            for raw_spk in raws:
                cands = sample_candidates.get((f, raw_spk), [])
                cands.sort(key=lambda item: item[0], reverse=True)
                samples[raw_spk] = [item[1] for item in cands[:3]]

            info = per_file[f]
            total = info["total"]
            verified = info["verified"]
            file_summaries.append({
                "source_file": f,
                "total": total,
                "verified": verified,
                "unverified": total - verified,
                "speaker_assigned": info["speaker_assigned"],
                "has_audio": info["has_audio"],
                "raw_speakers": raws,
                "mapped": mapped,
                "is_mapped": bool(raws) and all(bool(mapped.get(r)) for r in raws),
                "samples": samples,
            })

        return files, raw_speakers_by_file, file_summaries

    def filter_segments(
        self,
        *,
        file: str = "",
        raw_speaker: str = "",
        speaker: str = "",
        status: str = "all",
        overlapping: str = "all",
        q: str = "",
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        query_lower = q.strip().lower()
        matches: list[dict[str, Any]] = []

        for idx, row in enumerate(self.rows):
            if file and row.get("source_file") != file:
                continue
            if raw_speaker and row.get("speaker_raw") != raw_speaker:
                continue
            if speaker:
                row_sp = (row.get("speaker") or "").strip()
                if speaker == "__unassigned__":
                    if row_sp:
                        continue
                elif row_sp != speaker:
                    continue
            if status == "verified" and not row.get("verified"):
                continue
            if status == "unverified" and row.get("verified"):
                continue
            if overlapping == "clean" and self._overlaps[idx]:
                continue
            if overlapping == "overlapping" and not self._overlaps[idx]:
                continue
            if query_lower:
                haystack = " ".join(
                    str(row.get(k) or "")
                    for k in ("segment_id", "source_file", "whisper_text", "indic_text", "text_original")
                ).lower()
                if query_lower not in haystack:
                    continue
            matches.append(row)

        total_matching = len(matches)
        if limit <= 0:
            items = matches[offset:]
        else:
            items = matches[offset:offset + limit]

        return {
            "total_matching": total_matching,
            "offset": offset,
            "limit": limit,
            "items": items,
        }


def create_app(
    jsonl_path: Path | None = None,
    audio_dirs: list[Path] | None = None,
    *,
    voice_speaker: str = VOICE_SPEAKER,
    default_speakers: list[str] | None = None,
    dataset_dir: Path | None = None,
    hidden_dirs: list[Path] | None = None,
    show_progress: bool = False,
) -> FastAPI:
    app = FastAPI(title="Mother AI — Audio Validator", version="2.0.0")
    state = ValidatorState(
        jsonl_path=jsonl_path,
        audio_dirs=audio_dirs or DEFAULT_AUDIO_DIRS,
        voice_speaker=voice_speaker,
        default_speakers=default_speakers,
        dataset_dir=dataset_dir,
        hidden_dirs=hidden_dirs,
        show_progress=show_progress,
    )
    app.state.validator = state

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    def _base_metadata(include_audio_available: bool = False) -> dict[str, Any]:
        with state._lock:
            files, raw_speakers_by_file, file_summaries = state.build_summaries()
            jsonl_rel = _rel_repo_path(state.jsonl_path) if state.jsonl_path else None
            out_rel = _rel_repo_path(state.out_path)
            payload: dict[str, Any] = {
                "jsonl_path": jsonl_rel,
                "out_path": out_rel,
                "available_jsonls": state.discover(),
                "audio_count": len(state.audio_map),
                "missing_audio": [f for f in files if f not in state.audio_map],
                "files": files,
                "raw_speakers_by_file": raw_speakers_by_file,
                "file_summaries": file_summaries,
                "speakers": list(state.speakers),
                "mappings": state.mappings,
                "total": len(state.rows),
                "verified_count": state._verified_count,
            }
            if include_audio_available:
                payload["audio_available"] = sorted(state.audio_map.keys())
            return payload

    @app.get("/api/bootstrap")
    def get_bootstrap() -> dict[str, Any]:
        return _base_metadata(include_audio_available=False)

    @app.get("/api/state")
    def get_state(include_segments: bool = Query(True)) -> dict[str, Any]:
        payload = _base_metadata(include_audio_available=True)
        if include_segments:
            with state._lock:
                payload["segments"] = state.rows
        return payload

    @app.get("/api/segments")
    def get_segments(
        file: str = Query(""),
        raw_speaker: str = Query(""),
        speaker: str = Query(""),
        status: str = Query("all"),
        overlapping: str = Query("all"),
        q: str = Query(""),
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=0, le=5000),
    ) -> dict[str, Any]:
        with state._lock:
            return state.filter_segments(
                file=file,
                raw_speaker=raw_speaker,
                speaker=speaker,
                status=status,
                overlapping=overlapping,
                q=q,
                offset=offset,
                limit=limit,
            )

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        return state.overview()

    @app.get("/api/speaker-queue")
    def get_speaker_queue(
        status: str = Query("todo", pattern="^(todo|low|done)$"),
        offset: int = Query(0, ge=0),
        limit: int = Query(10, ge=1, le=50),
    ) -> dict[str, Any]:
        return state.speaker_queue(status, offset, limit)

    @app.get("/api/recordings")
    def get_recordings(queue: str = Query("voice", pattern="^(main|voice|speech|all)$")) -> list[dict[str, Any]]:
        return state.recordings(queue)

    @app.get("/api/recording")
    def get_recording(file: str = Query(...)) -> dict[str, Any]:
        return state.recording(file)

    @app.get("/api/audio-clip")
    def get_audio_clip(
        file: str = Query(...),
        start: float = Query(..., ge=0.0),
        end: float = Query(..., gt=0.0),
        pad: float = Query(0.25, ge=0.0, le=5.0),
    ) -> Response:
        wav_path = state.audio_map.get(file)
        if not wav_path or not wav_path.exists():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {file}")
        if end <= start:
            raise HTTPException(status_code=400, detail="end must be greater than start")

        mtime_ns = wav_path.stat().st_mtime_ns
        cache_key = (str(wav_path), mtime_ns, round(start, 4), round(end, 4), round(pad, 4))
        wav_bytes = state.clip_cache.get(cache_key)
        if wav_bytes is None:
            wav_bytes = slice_wav_bytes(wav_path, start=start, end=end, pad=pad)
            state.clip_cache.put(cache_key, wav_bytes)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/speakers")
    def add_speaker(payload: AddSpeakerRequest) -> dict[str, Any]:
        cleaned = state.ensure_speaker(payload.name)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Speaker name cannot be blank")
        return {"speakers": list(state.speakers), "added": cleaned}

    @app.post("/api/mapping")
    def update_mapping(payload: MappingRequest) -> dict[str, Any]:
        return _save_mappings([payload])

    @app.post("/api/mappings")
    def update_mappings(payload: list[MappingRequest]) -> dict[str, Any]:
        return _save_mappings(payload)

    def _save_mappings(requests: list[MappingRequest]) -> dict[str, Any]:
        with state._lock:
            results = [
                {"source_file": r.source_file, **state.apply_mapping(r.source_file, r.mapping, r.apply_to_segments)}
                for r in requests
            ]
            state.save_mappings()
            if any(r["updated"] for r in results):
                state.save_rows()
            return {
                "results": results,
                "updated_segments": sum(r["updated"] for r in results),
                "kept_segments": sum(r["kept"] for r in results),
                "speakers": list(state.speakers),
            }

    @app.post("/api/segment")
    def update_segment(payload: SegmentUpdateRequest) -> dict[str, Any]:
        return state.update_segment(payload)

    @app.post("/api/segments/batch")
    def update_segments_batch(payload: BatchSegmentUpdateRequest) -> dict[str, Any]:
        return state.update_segments_batch(payload.updates)

    @app.post("/api/bulk-fill-drafts")
    def bulk_fill_drafts(payload: BulkFillDraftsRequest) -> dict[str, Any]:
        return state.bulk_fill_drafts(payload.source_file, payload.field)

    @app.post("/api/save-all")
    def save_all() -> dict[str, Any]:
        with state._lock:
            state.save_rows()
            state.save_speakers()
            state.save_mappings()
            return {
                "saved": True,
                "out_path": str(state.out_path.as_posix()),
                "total": len(state.rows),
                "verified_count": state._verified_count,
            }

    @app.post("/api/select-jsonl")
    def select_jsonl(payload: SelectJsonlRequest) -> dict[str, Any]:
        candidate = _safe_resolve_under(REPO_ROOT / "data", REPO_ROOT / payload.path)
        if not candidate.exists() or candidate.suffix != ".jsonl":
            raise HTTPException(status_code=404, detail=f"JSONL not found: {payload.path}")
        if not state.can_open(candidate):
            raise HTTPException(status_code=400, detail="That file belongs to another persona. Restart with --persona.")
        state.switch_jsonl(candidate)
        return {"selected": payload.path, "total": len(state.rows)}

    return app


def persona_options(
    persona_id: str | None,
    jsonl: Path | None = None,
    voice_speaker: str | None = None,
    speakers: list[str] | None = None,
) -> dict[str, Any]:
    """Turn the CLI flags into `create_app` options, using the backend's persona registry."""
    sys.path.insert(0, str(REPO_ROOT / "backend"))
    from app.core.personas import DEFAULT_PERSONA_ID, get_persona_registry

    registry = get_persona_registry()
    folders = {p.persona_id: DEFAULT_INTERMEDIATE / "transcripts" / p.persona_id for p in registry}
    owner = next((pid for pid, folder in folders.items() if jsonl and _is_under(jsonl, folder)), None)
    if persona_id and owner and owner != persona_id:
        raise ValueError(f"--jsonl belongs to persona '{owner}', not '{persona_id}'.")
    persona = registry.get(persona_id or owner or DEFAULT_PERSONA_ID)

    voice = voice_speaker or persona.primary_speaker
    if speakers is None:
        speakers = [voice, persona.counterpart_speaker]
    if voice != speakers[0]:
        speakers = [voice, *(name for name in speakers if name != voice)]
    if len(set(speakers)) < 2 or len(set(speakers)) != len(speakers):
        raise ValueError("--speakers needs at least two different names.")

    # Pilot and older batch files are the mother's, so only other personas are kept to one folder.
    # An explicit --jsonl elsewhere is still allowed; its own folder is used then.
    dataset_dir = None if persona.persona_id == DEFAULT_PERSONA_ID else folders[persona.persona_id]
    if dataset_dir and jsonl and owner is None:
        dataset_dir = jsonl.resolve().parent
    return {
        "voice_speaker": voice,
        "default_speakers": speakers,
        "dataset_dir": dataset_dir,
        "hidden_dirs": [folder for pid, folder in folders.items() if pid != persona.persona_id],
    }


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run local Audio Validator web UI.")
    parser.add_argument("--jsonl", type=Path, default=None, help="Path to pilot_asr_comparison.jsonl")
    parser.add_argument("--persona", help="Whose calls these are, e.g. mother or sister. Default: taken from --jsonl, else mother.")
    parser.add_argument("--voice-speaker", help="Speaker of the 'voice clips' queue. Default: the persona's.")
    parser.add_argument("--speakers", nargs="+", metavar="NAME", help="Speaker buttons; the first two are used for pitch guesses (higher voice first).")
    parser.add_argument("--audio-dir", type=Path, action="append", default=None, help="Extra WAV directory")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    audio_dirs = list(DEFAULT_AUDIO_DIRS)
    if args.audio_dir:
        audio_dirs = args.audio_dir + audio_dirs

    try:
        options = persona_options(args.persona, args.jsonl, args.voice_speaker, args.speakers)
    except (LookupError, ValueError) as exc:
        parser.error(str(exc))
    app = create_app(jsonl_path=args.jsonl, audio_dirs=audio_dirs, show_progress=True, **options)
    print(f"Mother AI Audio Validator -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
