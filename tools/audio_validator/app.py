"""Local Audio Validator web app for Phase 1 post-Kaggle/Colab verification.

Features:
- Plays exact [start, end] audio slices from local WAV files (stdlib wave, no temp files)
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
import io
import json
import wave
from pathlib import Path
from typing import Any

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


class SelectJsonlRequest(BaseModel):
    path: str


def _safe_resolve_under(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path outside allowed directory") from exc
    return resolved_target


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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def discover_audio_files(
    audio_dirs: list[Path],
    *,
    show_progress: bool = False,
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    wavs: list[Path] = []
    for directory in audio_dirs:
        if directory.exists():
            wavs.extend(sorted(directory.rglob("*.wav")))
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
        if p.name == "run_metrics.jsonl":
            continue
        try:
            results.append(str(p.relative_to(REPO_ROOT).as_posix()))
        except ValueError:
            results.append(str(p.as_posix()))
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
        self.audio_map = discover_audio_files(audio_dirs, show_progress=show_progress)
        self.data_dir = DEFAULT_INTERMEDIATE
        self.jsonl_path = self._pick_default_jsonl(jsonl_path)
        self.meta_dir = self.jsonl_path.parent if self.jsonl_path else (DEFAULT_INTERMEDIATE / "pilot_outputs")
        self.out_path = self._derive_out_path(self.jsonl_path)
        self.rows: list[dict[str, Any]] = []
        self.speakers: list[str] = list(DEFAULT_SPEAKERS)
        self.mappings: dict[str, dict[str, str]] = {}
        self.reload()

    def _pick_default_jsonl(self, explicit: Path | None) -> Path | None:
        if explicit is not None:
            return explicit
        candidates = [
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_verified.jsonl",
            DEFAULT_INTERMEDIATE / "pilot_outputs" / "pilot_asr_comparison.jsonl",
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

    def reload(self) -> None:
        self.audio_map = discover_audio_files(
            self.audio_dirs, show_progress=self.show_progress
        )
        if self.jsonl_path and self.jsonl_path.exists():
            self.meta_dir = self.jsonl_path.parent
            self.out_path = self._derive_out_path(self.jsonl_path)
            self.rows = load_jsonl(self.jsonl_path, show_progress=self.show_progress)
        else:
            self.rows = []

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
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.speakers_file.write_text(json.dumps(self.speakers, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_mappings(self) -> None:
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.mappings_file.write_text(json.dumps(self.mappings, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_rows(self) -> None:
        write_jsonl(self.out_path, self.rows)

    def ensure_speaker(self, name: str) -> str:
        cleaned = name.strip()
        if cleaned and cleaned not in self.speakers:
            self.speakers.append(cleaned)
            self.save_speakers()
        return cleaned

    def switch_jsonl(self, path: Path) -> None:
        self.jsonl_path = path
        self.reload()


def create_app(
    jsonl_path: Path | None = None,
    audio_dirs: list[Path] | None = None,
    *,
    show_progress: bool = False,
) -> FastAPI:
    app = FastAPI(title="Mother AI — Audio Validator", version="1.0.0")
    state = ValidatorState(
        jsonl_path=jsonl_path,
        audio_dirs=audio_dirs or DEFAULT_AUDIO_DIRS,
        show_progress=show_progress,
    )
    app.state.validator = state

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        files = sorted({r.get("source_file", "") for r in state.rows if r.get("source_file")})
        raw_speakers_by_file: dict[str, list[str]] = {}
        for f in files:
            raws = sorted({r.get("speaker_raw", "") for r in state.rows if r.get("source_file") == f and r.get("speaker_raw")})
            raw_speakers_by_file[f] = raws

        jsonl_rel = None
        if state.jsonl_path:
            try:
                jsonl_rel = str(state.jsonl_path.relative_to(REPO_ROOT).as_posix())
            except ValueError:
                jsonl_rel = str(state.jsonl_path.as_posix())

        try:
            out_rel = str(state.out_path.relative_to(REPO_ROOT).as_posix())
        except ValueError:
            out_rel = str(state.out_path.as_posix())

        return {
            "jsonl_path": jsonl_rel,
            "out_path": out_rel,
            "available_jsonls": discover_jsonl_files(DEFAULT_INTERMEDIATE),
            "audio_available": sorted(state.audio_map.keys()),
            "missing_audio": [f for f in files if f not in state.audio_map],
            "files": files,
            "raw_speakers_by_file": raw_speakers_by_file,
            "speakers": state.speakers,
            "mappings": state.mappings,
            "total": len(state.rows),
            "verified_count": sum(1 for r in state.rows if r.get("verified")),
            "segments": state.rows,
        }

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
        wav_bytes = slice_wav_bytes(wav_path, start=start, end=end, pad=pad)
        return Response(content=wav_bytes, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/speakers")
    def add_speaker(payload: AddSpeakerRequest) -> dict[str, Any]:
        cleaned = state.ensure_speaker(payload.name)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Speaker name cannot be blank")
        return {"speakers": state.speakers, "added": cleaned}

    @app.post("/api/mapping")
    def update_mapping(payload: MappingRequest) -> dict[str, Any]:
        clean_map: dict[str, str] = {}
        for raw, assigned in payload.mapping.items():
            raw_k = raw.strip()
            assigned_v = state.ensure_speaker(assigned)
            if raw_k and assigned_v:
                clean_map[raw_k] = assigned_v

        state.mappings[payload.source_file] = clean_map
        state.save_mappings()

        updated_count = 0
        if payload.apply_to_segments:
            for r in state.rows:
                if r.get("source_file") == payload.source_file:
                    raw = r.get("speaker_raw", "")
                    if raw in clean_map:
                        r["speaker"] = clean_map[raw]
                        updated_count += 1
            if state.rows:
                state.save_rows()

        return {
            "source_file": payload.source_file,
            "mapping": clean_map,
            "updated_segments": updated_count,
            "speakers": state.speakers,
        }

    @app.post("/api/segment")
    def update_segment(payload: SegmentUpdateRequest) -> dict[str, Any]:
        for r in state.rows:
            if r.get("segment_id") == payload.segment_id:
                if payload.speaker is not None:
                    r["speaker"] = state.ensure_speaker(payload.speaker) if payload.speaker.strip() else ""
                if payload.text_original is not None:
                    r["text_original"] = payload.text_original
                if payload.verified is not None:
                    r["verified"] = payload.verified
                state.save_rows()
                return {
                    "segment": r,
                    "speakers": state.speakers,
                    "verified_count": sum(1 for row in state.rows if row.get("verified")),
                }
        raise HTTPException(status_code=404, detail=f"Segment not found: {payload.segment_id}")

    @app.post("/api/save-all")
    def save_all() -> dict[str, Any]:
        state.save_rows()
        state.save_speakers()
        state.save_mappings()
        return {
            "saved": True,
            "out_path": str(state.out_path.as_posix()),
            "total": len(state.rows),
            "verified_count": sum(1 for r in state.rows if r.get("verified")),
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
