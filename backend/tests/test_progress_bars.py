"""Tests verifying tqdm real-time progress bars across ingestion, memory, voice, and GPU notebooks."""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import wave

import pytest

from app.core.config import Settings
from app.ingestion.dataset_validator import validate_curated_dir
from app.ingestion.inventory import build_inventory
from app.ingestion.text_processor import parse_whatsapp_file
from app.memory.evaluate import (
    build_synthetic_benchmark_corpus,
    evaluate_retrieval,
    generate_synthetic_eval_questions,
)
from app.memory.loader import load_curated_dataset
from app.memory.memory_manager import MemoryManager
from app.voice.tts import LocalFallbackTTSBackend
from app.voice.voice_evaluator import (
    BENCHMARK_SENTENCES,
    evaluate_tts_benchmark,
    measure_mother_voice_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)
    return env


def _write_pcm_wav(path: Path, *, duration_sec: float = 0.25, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(sample_rate * duration_sec)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(12000 * math.sin(2.0 * math.pi * 200.0 * (i / sample_rate)))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    path.write_bytes(buf.getvalue())


def test_tqdm_declared_in_requirements_core():
    req_text = (BACKEND_DIR / "requirements-core.txt").read_text(encoding="utf-8")
    assert any(
        line.strip().lower().startswith("tqdm")
        for line in req_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def test_ingestion_cli_scripts_emit_tqdm_progress_to_stderr(tmp_path: Path):
    env = _subproc_env()

    # 1. inventory CLI
    raw_audio = tmp_path / "raw_audio"
    raw_text = tmp_path / "raw_text"
    inter_dir = tmp_path / "intermediate"
    raw_audio.mkdir()
    (raw_text / "whatsapp").mkdir(parents=True)
    (raw_text / "whatsapp" / "chat.txt").write_text(
        "12/05/24, 9:31 pm - Amma: சாப்பிட்டாயா?\n", encoding="utf-8"
    )

    inv_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.ingestion.inventory",
            "--raw-audio",
            str(raw_audio),
            "--raw-text",
            str(raw_text),
            "--out-dir",
            str(inter_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert inv_proc.returncode == 0, inv_proc.stderr
    assert "Inventorying raw files" in inv_proc.stderr
    assert "Inventory saved:" in inv_proc.stdout

    # 2. audio_processor CLI (pre-populated dst WAV skips ffmpeg while running quality + pilot tqdm)
    raw_call = raw_audio / "sample_call.wav"
    norm_dir = inter_dir / "normalized_audio"
    norm_call = norm_dir / "sample_call.wav"
    _write_pcm_wav(raw_call, duration_sec=0.5)
    _write_pcm_wav(norm_call, duration_sec=0.5)

    aud_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.ingestion.audio_processor",
            "--raw-audio",
            str(raw_audio),
            "--out-dir",
            str(norm_dir),
            "--report-dir",
            str(inter_dir),
            "--pilot-minutes",
            "0.01",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert aud_proc.returncode == 0, aud_proc.stderr
    assert "Normalizing audio" in aud_proc.stderr
    assert "Selecting pilot audio" in aud_proc.stderr
    assert "Processed 1 audio files" in aud_proc.stdout

    # 3. text_processor CLI
    curated_dir = tmp_path / "curated"
    txt_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.ingestion.text_processor",
            "--raw-text",
            str(raw_text / "whatsapp"),
            "--out-dir",
            str(curated_dir),
            "--mother-name",
            "Amma",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert txt_proc.returncode == 0, txt_proc.stderr
    assert "Parsing WhatsApp chats" in txt_proc.stderr
    assert "Parsed 1 WhatsApp files" in txt_proc.stdout

    # 4. dataset_validator CLI keeps stdout pure JSON while stderr shows tqdm
    val_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.ingestion.dataset_validator",
            "--curated-dir",
            str(curated_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_proc.returncode == 0, val_proc.stderr
    assert "Validating curated datasets" in val_proc.stderr
    val_report = json.loads(val_proc.stdout)
    assert val_report["whatsapp_segments.jsonl"]["count"] == 1


def test_memory_and_voice_cli_scripts_emit_tqdm_and_pure_json_stdout(tmp_path: Path):
    env = _subproc_env()
    curated_dir = tmp_path / "curated"
    curated_dir.mkdir()
    (curated_dir / "whatsapp_segments.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "segment_id": "s1",
                        "conversation_id": "c1",
                        "source_type": "whatsapp",
                        "speaker": "mother",
                        "date": "12/05/24",
                        "time": "9:30 pm",
                        "text_original": "சாப்பிட்டாயா?",
                        "language": "ta",
                        "verified": True,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "segment_id": "s2",
                        "conversation_id": "c1",
                        "source_type": "whatsapp",
                        "speaker": "son",
                        "date": "12/05/24",
                        "time": "9:31 pm",
                        "text_original": "Yes Amma, had idli.",
                        "language": "en",
                        "verified": True,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. memory.loader CLI
    loader_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.memory.loader",
            "--curated-dir",
            str(curated_dir),
            "--in-memory",
            "--embedding-backend",
            "local_fallback",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert loader_proc.returncode == 0, loader_proc.stderr
    assert "Loading curated JSONL files" in loader_proc.stderr
    assert "Chunking & indexing conversations" in loader_proc.stderr
    loader_counts = json.loads(loader_proc.stdout)
    assert loader_counts["segments"] == 2
    assert loader_counts["chunks_indexed"] == 1

    # 2. memory.evaluate CLI
    eval_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.memory.evaluate",
            "--synthetic",
            "--embedding-backend",
            "local_fallback",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, eval_proc.stderr
    assert "Chunking & indexing conversations" in eval_proc.stderr
    assert "Evaluating retrieval" in eval_proc.stderr
    eval_report = json.loads(eval_proc.stdout)
    assert eval_report["total_questions"] == 60

    # 3. voice.tts CLI
    tts_out = tmp_path / "tts_out.wav"
    tts_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.voice.tts",
            "--text",
            "Good morning amma",
            "--language",
            "en",
            "--out",
            str(tts_out),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tts_proc.returncode == 0, tts_proc.stderr
    assert "TTS synthesis" in tts_proc.stderr
    tts_summary = json.loads(tts_proc.stdout)
    assert tts_summary["ai_generated"] is True

    # 4. voice.voice_evaluator CLI
    ve_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.voice.voice_evaluator",
            "--synthetic",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ve_proc.returncode == 0, ve_proc.stderr
    assert "TTS benchmark" in ve_proc.stderr
    ve_report = json.loads(ve_proc.stdout)
    assert ve_report["benchmark"]["total_sentences"] == 36


def test_show_progress_false_suppresses_stderr_across_library_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    raw_audio = tmp_path / "ra"
    raw_text = tmp_path / "rt"
    raw_audio.mkdir()
    raw_text.mkdir()
    chat = raw_text / "chat.txt"
    chat.write_text("12/05/24, 9:31 pm - Amma: Hi\n", encoding="utf-8")

    build_inventory(raw_audio, raw_text, show_progress=False)
    parse_whatsapp_file(chat, "wa_1", mother_name="Amma", show_progress=False)
    validate_curated_dir(tmp_path, show_progress=False)
    load_curated_dataset(tmp_path, show_progress=False)

    mgr = MemoryManager.from_settings(
        Settings(embedding_backend="local_fallback"),
        use_in_memory=True,
    )
    try:
        convs, segs, mems = build_synthetic_benchmark_corpus()
        mgr.ingest_dataset(convs, segs, mems, show_progress=False)
        questions = generate_synthetic_eval_questions()[:3]
        evaluate_retrieval(mgr, questions, modes=("hybrid",), show_progress=False)
    finally:
        mgr.close()

    measure_mother_voice_dataset(
        rows=[{"speaker": "mother", "duration_sec": 1.0}],
        show_progress=False,
    )
    evaluate_tts_benchmark(
        LocalFallbackTTSBackend(),
        sentences=BENCHMARK_SENTENCES[:2],
        show_progress=False,
    )

    captured = capsys.readouterr()
    assert captured.err == ""


def test_gpu_notebooks_use_tqdm_and_parse_cleanly():
    notebook_expectations = {
        "01_pilot_diarization_dual_asr_colab.ipynb": True,
        "01_pilot_diarization_dual_asr_kaggle.ipynb": True,
        "02_batch_transcription.ipynb": True,
        "03_tts_voice_evaluation.ipynb": False,
    }

    for nb_name, uses_subproc_runner in notebook_expectations.items():
        nb_path = REPO_ROOT / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4

        cell_sources: list[str] = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            lines = cell.get("source", [])
            if lines and lines[0].startswith("%%writefile"):
                code = "".join(lines[1:])
            else:
                code = "".join(l for l in lines if not l.lstrip().startswith("!"))
            ast.parse(code, filename=f"{nb_name}:cell_{idx}")
            cell_sources.append("".join(lines))

        combined = "\n".join(cell_sources)
        assert "tqdm" in combined, f"{nb_name} missing tqdm"

        if uses_subproc_runner:
            assert "PYTHONUNBUFFERED" in combined
            assert "bufsize=0" in combined
            assert "from tqdm import tqdm" in combined
        else:
            assert "from tqdm.auto import tqdm" in combined
