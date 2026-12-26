"""Tests verifying tqdm real-time progress bars across ingestion, memory, voice, and GPU notebooks."""

from __future__ import annotations

import ast
import codecs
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


def test_batch_notebook_kaggle_indic_only_and_live_tqdm_execution(tmp_path: Path):
    nb_path = REPO_ROOT / "notebooks" / "02_batch_transcription.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells_src = ["".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"]
    combined = "\n".join(cells_src)

    # Dedicated Kaggle + IndicConformer assertions (no Colab, no faster-whisper, no tqdm.auto widget comms)
    assert "google.colab" not in combined
    assert "faster_whisper" not in combined
    assert "faster-whisper" not in combined
    assert "tqdm.auto" not in combined
    assert "MPLBACKEND=Agg" in combined
    assert "unzip" in combined and "'-o'" in combined
    assert "ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large" in combined

    # Extract exact %%writefile /tmp/batch_stage1_diarize.py and /tmp/batch_stage2_indic.py scripts
    stage1_src = ""
    stage2_src = ""
    for src in cells_src:
        if src.startswith("%%writefile /tmp/batch_stage1_diarize.py"):
            stage1_src = src.split("\n", 1)[1]
        elif src.startswith("%%writefile /tmp/batch_stage2_indic.py"):
            stage2_src = src.split("\n", 1)[1]
    assert stage1_src and stage2_src

    stage1_script = tmp_path / "batch_stage1_diarize.py"
    stage2_script = tmp_path / "batch_stage2_indic.py"
    stage1_script.write_text(stage1_src, encoding="utf-8")
    stage2_script.write_text(stage2_src, encoding="utf-8")

    # Create synthetic 16 kHz mono WAV inputs + output directory
    wav_dir = tmp_path / "wavs"
    out_dir = tmp_path / "transcripts"
    out_dir.mkdir()
    wav1 = wav_dir / "call_01.wav"
    wav2 = wav_dir / "call_02.wav"
    _write_pcm_wav(wav1, duration_sec=0.8)
    _write_pcm_wav(wav2, duration_sec=0.8)

    # Create minimal stub packages on PYTHONPATH so both stage scripts execute end-to-end
    stubs = tmp_path / "stubs"
    (stubs / "pyannote" / "audio").mkdir(parents=True)
    (stubs / "nemo" / "collections" / "asr").mkdir(parents=True)
    (stubs / "soundfile").mkdir(parents=True)
    (stubs / "torch").mkdir(parents=True)
    (stubs / "huggingface_hub").mkdir(parents=True)

    (stubs / "torch" / "__init__.py").write_text(
        "\n".join(
            [
                "class _Cuda:",
                "    @staticmethod",
                "    def is_available(): return False",
                "cuda = _Cuda()",
                "def device(name): return name",
                "class _Tensor:",
                "    def __init__(self, arr): self.arr = arr",
                "    def unsqueeze(self, dim): return self",
                "def from_numpy(arr): return _Tensor(arr)",
            ]
        ),
        encoding="utf-8",
    )
    (stubs / "soundfile" / "__init__.py").write_text(
        "\n".join(
            [
                "import struct, wave",
                "class _Arr:",
                "    def __init__(self, n): self.n = n; self.ndim = 1",
                "    def __len__(self): return self.n",
                "    def __getitem__(self, s): return _Arr(max(0, (s.stop or self.n) - (s.start or 0)))",
                "def read(path, dtype='float32'):",
                "    with wave.open(path, 'rb') as wf:",
                "        return _Arr(wf.getnframes()), wf.getframerate()",
                "def write(path, data, sr):",
                "    with wave.open(path, 'wb') as wf:",
                "        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)",
                "        wf.writeframes(struct.pack('<' + 'h' * len(data), *([0] * len(data))))",
            ]
        ),
        encoding="utf-8",
    )
    (stubs / "pyannote" / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "pyannote" / "audio" / "__init__.py").write_text(
        "\n".join(
            [
                "class _Turn:",
                "    def __init__(self, s, e): self.start = s; self.end = e",
                "class _Ann:",
                "    def itertracks(self, yield_label=True):",
                "        return [(_Turn(0.0, 0.4), None, 'SPEAKER_00'), (_Turn(0.4, 0.8), None, 'SPEAKER_01')]",
                "class Pipeline:",
                "    @classmethod",
                "    def from_pretrained(cls, *a, **kw): return cls()",
                "    def to(self, dev): return self",
                "    def __call__(self, inp, num_speakers=2): return _Ann()",
            ]
        ),
        encoding="utf-8",
    )
    (stubs / "huggingface_hub" / "__init__.py").write_text(
        "\n".join(
            [
                "def list_repo_files(repo, token=None): return ['indic.nemo']",
                "def hf_hub_download(repo, fname, token=None): return '/fake/indic.nemo'",
            ]
        ),
        encoding="utf-8",
    )
    (stubs / "nemo" / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "nemo" / "collections" / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "nemo" / "collections" / "asr" / "__init__.py").write_text(
        "\n".join(
            [
                "class _Model:",
                "    def freeze(self): pass",
                "    def to(self, dev): return self",
                "    def transcribe(self, paths, batch_size=1, language_id='ta', verbose=False):",
                "        return ['வணக்கம் அம்மா'] * len(paths)",
                "class _ASRModel:",
                "    @staticmethod",
                "    def restore_from(path, map_location='cpu'): return _Model()",
                "class _Models:",
                "    ASRModel = _ASRModel",
                "models = _Models()",
            ]
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "batch_config.json"
    s1_stats_path = tmp_path / "batch_stage1_stats.json"
    s2_stats_path = tmp_path / "batch_stage2_stats.json"
    cfg_path.write_text(
        json.dumps(
            {
                "runtime": "kaggle",
                "asr_model": "indic",
                "wav_files": [str(wav1), str(wav2)],
                "all_wavs": [str(wav1), str(wav2)],
                "out_dir": str(out_dir),
                "num_speakers": 2,
                "indic_repo": "ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large",
                "indic_decoder": "rnnt",
                "indic_language_id": "ta",
                "checkpoint_every": 1,
                "min_turn_sec": 0.35,
                "max_merge_gap_sec": 0.4,
                "overlap_tolerance_sec": 0.05,
                "resume": True,
            }
        ),
        encoding="utf-8",
    )

    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = str(stubs)
    sub_env["HF_TOKEN"] = "hf_test_token"
    sub_env["MPLBACKEND"] = "Agg"
    sub_env["PYTHONUNBUFFERED"] = "1"
    sub_env["BATCH_CONFIG_PATH"] = str(cfg_path)
    sub_env["BATCH_STAGE1_STATS_PATH"] = str(s1_stats_path)
    sub_env["BATCH_STAGE2_STATS_PATH"] = str(s2_stats_path)

    def _stream_run(script: Path) -> str:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            env=sub_env,
            bufsize=0,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        chunks: list[str] = []
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            chunks.append(dec.decode(chunk))
        chunks.append(dec.decode(b"", final=True))
        rc = proc.wait()
        output = "".join(chunks)
        assert rc == 0, output
        return output

    out1 = _stream_run(stage1_script)
    assert "[Stage 1] Diarizing:" in out1
    assert "100%" in out1

    out2 = _stream_run(stage2_script)
    assert "[Stage 2] IndicConformer:" in out2
    assert "100%" in out2

    rows = [
        json.loads(line)
        for line in (out_dir / "batch_transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 4
    assert all(r["asr_model_used"] == "indic" for r in rows)
    assert all(r["indic_text"] == "வணக்கம் அம்மா" for r in rows)
    assert all(r["detected_language"] == "ta" for r in rows)
    assert all(r["whisper_text"] == "" for r in rows)

    progress = json.loads((out_dir / "batch_progress.json").read_text(encoding="utf-8"))
    assert set(progress["completed"]) == {"call_01.wav", "call_02.wav"}

    # Runner cell: two workers on separate GPUs, resuming the two finished calls above
    runner_src = next(src for src in cells_src if "def merge_shards" in src)
    for old, new in {
        "'/tmp/asrenv/bin/python'": repr(sys.executable),
        "'/tmp/nemoenv/bin/python'": repr(sys.executable),
        "'/tmp/batch_stage1_diarize.py'": repr(str(stage1_script)),
        "'/tmp/batch_stage2_indic.py'": repr(str(stage2_script)),
        "Path('/tmp')": f"Path({str(tmp_path)!r})",
        "env.pop('PYTHONPATH', None)": f"env['PYTHONPATH'] = {str(stubs)!r}",
    }.items():
        assert old in runner_src
        runner_src = runner_src.replace(old, new)
    wavs = [wav1, wav2]
    for idx in range(3, 7):
        wavs.append(wav_dir / f"call_{idx:02d}.wav")
        _write_pcm_wav(wavs[-1], duration_sec=0.8)
    # An interrupted run left call_03 diarized in a shard, plus one row of an unfinished call.
    shard = out_dir / "shards" / "stage1_gpu1"
    shard.mkdir(parents=True)
    left = [
        {**rows[0], "source_file": name, "conversation_id": cid, "segment_id": f"{cid}_seg_0001", "indic_text": ""}
        for name, cid in (("call_03.wav", "batch_conv_0003"), ("call_04.wav", "batch_conv_0004"))
    ]
    (shard / "batch_transcripts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in left), encoding="utf-8"
    )
    (shard / "batch_progress.json").write_text(
        json.dumps({"completed": {"call_03.wav": {}}, "next_conv_index": 4}), encoding="utf-8"
    )
    namespace = {
        "Path": Path, "OUT_DIR": out_dir, "RUN_STARTED": 0.0, "HF_TOKEN": "hf_test_token",
        "wav_files": wavs, "all_wavs": wavs, "wav_duration_sec": lambda p: 0.8,
        "NUM_GPUS": 2, "NUM_SPEAKERS": 2, "INDIC_REPO": "r", "INDIC_DECODER": "rnnt",
        "INDIC_LANGUAGE_ID": "ta", "INDIC_BATCH_SIZE": 8, "CHECKPOINT_EVERY": 200,
        "MIN_TURN_SEC": 0.35, "MAX_MERGE_GAP_SEC": 0.4, "OVERLAP_TOLERANCE_SEC": 0.05, "RESUME": True,
        "ASR_INSTALL_S": 0.0, "NEMO_INSTALL_S": 0.0, "GPU_COST_PER_HOUR": 0.0, "COST_CURRENCY": "INR",
    }
    exec(compile(runner_src, "runner_cell", "exec"), namespace)

    merged = [json.loads(l) for l in (out_dir / "batch_transcripts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(merged) == 4 + 1 + 3 * 2
    assert len({r["segment_id"] for r in merged}) == len(merged)
    assert len({(r["conversation_id"], r["source_file"]) for r in merged}) == 6
    assert len({r["conversation_id"] for r in merged}) == 6
    assert all(r["indic_text"] == "வணக்கம் அம்மா" for r in merged)
    assert len(json.loads((out_dir / "batch_progress.json").read_text(encoding="utf-8"))["completed"]) == 6
    assert not (out_dir / "shards").exists()
    assert (tmp_path / "batch_stage1_stats_1.json").exists() and (tmp_path / "batch_stage2_stats_1.json").exists()
    assert namespace["metrics"]["files_processed"] == 3
    assert namespace["metrics"]["indic_rows"] == 7

    # One failing GPU must not lose the other GPU's finished recordings
    _write_pcm_wav(wav_dir / "call_07.wav", duration_sec=0.8)
    wavs += [wav_dir / "call_07.wav", wav_dir / "missing.wav"]
    with pytest.raises(AssertionError, match="stage1 failed"):
        exec(compile(runner_src, "runner_cell", "exec"), namespace)
    progress = json.loads((out_dir / "batch_progress.json").read_text(encoding="utf-8"))
    assert "call_07.wav" in progress["completed"] and "missing.wav" not in progress["completed"]
