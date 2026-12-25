"""Local Audio Validator web app for Phase 1 post-Kaggle/Colab verification.

Features:
- Plays exact [start, end] audio slices from local WAV files (stdlib wave + LRU clip cache)
- Fast startup, O(1) segment lookup, line-cached atomic JSONL writes, and paginated/Focus API
- Create custom speaker names (starts with presets: mother, son)
- Assign per-recording speaker mappings (SPEAKER_00/SPEAKER_01 -> speaker name)
- Override individual segment speakers
- Compare faster-whisper vs AI4Bharat IndicConformer transcripts side by side
- Edit `text_original`, toggle `verified`, and save to JSONL on disk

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
from pathlib import Path
import threading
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
    tmp.replace(path)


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
        show_progress: bool = False,
    ) -> None:
        self.audio_dirs = audio_dirs
        self.show_progress = show_progress
        self._lock = threading.RLock()
        self.audio_map: dict[str, Path] = {}
        self.data_dir = DEFAULT_INTERMEDIATE
        self.jsonl_path = self._pick_default_jsonl(jsonl_path)
        self.meta_dir = self.jsonl_path.parent if self.jsonl_path else (DEFAULT_INTERMEDIATE / "pilot_outputs")
        self.out_path = self._derive_out_path(self.jsonl_path)
        self.rows: list[dict[str, Any]] = []
        self._row_lines: list[str] = []
        self._index_by_id: dict[str, int] = {}
        self._verified_count: int = 0
        self.speakers: list[str] = list(DEFAULT_SPEAKERS)
        self.mappings: dict[str, dict[str, str]] = {}
        self.available_jsonls: list[str] = []
        self.clip_cache = _ClipCache()
        self.reload()

    def _pick_default_jsonl(self, explicit: Path | None) -> Path | None:
        if explicit is not None:
            return explicit
        candidates = [
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_verified.jsonl",
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_comparison.jsonl",
            DEFAULT_INTERMEDIATE / "transcripts" / "batch_transcripts_verified.jsonl",
            DEFAULT_INTERMEDIATE / "transcripts" / "batch_transcripts.jsonl",
        ]
        for c in candidates:
            if c.exists():
                return c
        discovered = discover_jsonl_files(DEFAULT_INTERMEDIATE)
        return (REPO_ROOT / discovered[0]) if discovered else None

    @staticmethod
    def _derive_out_path(jsonl_path: Path | None) -> Path:
        if jsonl_path is None:
            return DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_verified.jsonl"
        if jsonl_path.name.endswith("_verified.jsonl"):
            return jsonl_path
        stem = jsonl_path.stem.replace("_comparison", "")
        return jsonl_path.with_name(f"{stem}_verified.jsonl")

    @property
    def speakers_file(self) -> Path:
        return self.meta_dir / "speakers.json"

    @property
    def mappings_file(self) -> Path:
        return self.meta_dir / "speaker_mappings.json"

    def _rebuild_indices(self) -> None:
        self._row_lines = [_serialize_row(r) for r in self.rows]
        self._index_by_id = {}
        verified_count = 0
        for idx, row in enumerate(self.rows):
            seg_id = row.get("segment_id")
            if seg_id is not None:
                self._index_by_id[str(seg_id)] = idx
            if row.get("verified"):
                verified_count += 1
        self._verified_count = verified_count

    def reload(self) -> None:
        with self._lock:
            self.audio_map = discover_audio_files(
                self.audio_dirs, show_progress=self.show_progress
            )
            self.available_jsonls = discover_jsonl_files(DEFAULT_INTERMEDIATE)
            self.clip_cache.clear()
            if self.jsonl_path and self.jsonl_path.exists():
                self.meta_dir = self.jsonl_path.parent
                self.out_path = self._derive_out_path(self.jsonl_path)
                self.rows = load_jsonl(self.jsonl_path, show_progress=self.show_progress)
            else:
                self.rows = []
            self._rebuild_indices()

            if self.speakers_file.exists():
                saved = json.loads(self.speakers_file.read_text(encoding="utf-8"))
                if isinstance(saved, list):
                    merged = list(DEFAULT_SPEAKERS)
                    for name in saved:
                        s = str(name).strip()
                        if s and s not in merged:
                            merged.append(s)
                    self.speakers = merged
            else:
                self.speakers = list(DEFAULT_SPEAKERS)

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
            self.jsonl_path = path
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

        if changed:
            self._row_lines[idx] = _serialize_row(row)

        return row, changed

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

        for row in self.rows:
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
            if overlapping == "clean" and row.get("overlapping", False):
                continue
            if overlapping == "overlapping" and not row.get("overlapping", False):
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
    show_progress: bool = False,
) -> FastAPI:
    app = FastAPI(title="Mother AI — Audio Validator", version="1.1.0")
    state = ValidatorState(
        jsonl_path=jsonl_path,
        audio_dirs=audio_dirs or DEFAULT_AUDIO_DIRS,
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
                "available_jsonls": discover_jsonl_files(DEFAULT_INTERMEDIATE),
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
        with state._lock:
            clean_map: dict[str, str] = {}
            for raw, assigned in payload.mapping.items():
                raw_k = raw.strip()
                assigned_v = state.ensure_speaker(assigned)
                if raw_k and assigned_v:
                    clean_map[raw_k] = assigned_v

            state.mappings[payload.source_file] = clean_map
            state.save_mappings()

            updated_count = 0
            rows_dirty = False
            if payload.apply_to_segments:
                for idx, r in enumerate(state.rows):
                    if r.get("source_file") == payload.source_file:
                        raw = r.get("speaker_raw", "")
                        if raw in clean_map:
                            target_sp = clean_map[raw]
                            if (r.get("speaker") or "") != target_sp:
                                r["speaker"] = target_sp
                                state._row_lines[idx] = _serialize_row(r)
                                rows_dirty = True
                            updated_count += 1
                if rows_dirty:
                    state.save_rows()

            return {
                "source_file": payload.source_file,
                "mapping": clean_map,
                "updated_segments": updated_count,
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
        state.switch_jsonl(candidate)
        return {"selected": payload.path, "total": len(state.rows)}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run local Audio Validator web UI.")
    parser.add_argument("--jsonl", type=Path, default=None, help="Path to pilot_asr_comparison.jsonl")
    parser.add_argument("--audio-dir", type=Path, action="append", default=None, help="Extra WAV directory")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    audio_dirs = list(DEFAULT_AUDIO_DIRS)
    if args.audio_dir:
        audio_dirs = args.audio_dir + audio_dirs

    app = create_app(jsonl_path=args.jsonl, audio_dirs=audio_dirs, show_progress=True)
    print(f"Mother AI Audio Validator -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
