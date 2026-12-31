"""Tests for reference transcripts, the voice dataset exporter, and the IndicF5 notebook flow."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import re
import struct
import sys
import types
import wave

from fastapi.testclient import TestClient
import httpx
import pytest

from app.api.deps import get_tts_backend, get_voice_settings
from app.core.config import Settings
from app.ingestion.dataset_validator import validate_voice_dataset
from app.main import app
from app.voice.dataset_exporter import export_voice_dataset, load_rows
from app.voice.tts import ColabHTTPTTSBackend, resolve_reference_text

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "03_tts_voice_evaluation.ipynb"
REF_TEXT = "சாப்பிட்டியா கண்ணா?"


def _wav(seconds: float, rate: int = 16000, amplitude: float = 0.3) -> bytes:
    samples = [
        int(amplitude * 32767 * math.sin(2 * math.pi * 200 * i / rate))
        for i in range(int(seconds * rate))
    ]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


@pytest.fixture
def remote_bodies(monkeypatch) -> list[bytes]:
    bodies: list[bytes] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        return httpx.Response(200, content=_wav(0.3), headers={"content-type": "audio/wav"})

    def _post(url, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr(httpx, "post", _post)
    return bodies


def test_reference_text_explicit_beats_sidecar(tmp_path: Path):
    ref = tmp_path / "mother_ref_01.wav"
    assert resolve_reference_text(None, ref) == ""
    ref.with_suffix(".txt").write_text(f"{REF_TEXT}\n", encoding="utf-8-sig")
    assert resolve_reference_text(None, ref) == REF_TEXT
    assert resolve_reference_text(" typed ", ref) == "typed"


def test_api_sends_reference_text_to_gpu_server(tmp_path: Path, remote_bodies: list[bytes]):
    ref = tmp_path / "mother_ref_01.wav"
    ref.write_bytes(_wav(0.5))
    ref.with_suffix(".txt").write_text(REF_TEXT, encoding="utf-8")
    settings = Settings(voice_output_dir=tmp_path / "out", voice_default_reference_audio=ref)
    app.dependency_overrides[get_voice_settings] = lambda: settings
    app.dependency_overrides[get_tts_backend] = lambda: ColabHTTPTTSBackend("https://gpu.test/synthesize")
    try:
        client = TestClient(app)
        url = "/api/v1/voice/synthesize"
        # Default reference clip -> its .txt sidecar
        assert client.post(url, json={"text": "வணக்கம்"}).status_code == 200
        # Uploaded clip -> the form field, never the default clip's sidecar
        upload = {"reference_audio": ("a.wav", _wav(0.5), "audio/wav")}
        assert client.post(
            url, data={"text": "வணக்கம்", "reference_text": "uploaded words"}, files=upload
        ).status_code == 200
        assert client.post(url, data={"text": "வணக்கம்"}, files=upload).status_code == 200
        assert client.post(
            "/api/v1/chat/voice",
            data={"reference_text": "chat words"},
            files={"audio": ("q.wav", _wav(0.5), "audio/wav"), **upload},
        ).status_code == 200
    finally:
        app.dependency_overrides.clear()
    assert REF_TEXT.encode() in remote_bodies[0]
    assert b"uploaded words" in remote_bodies[1]
    assert b'name="reference_text"' not in remote_bodies[2]
    assert b"chat words" in remote_bodies[3]


def _row(idx: int, start: float, end: float, **extra) -> dict:
    return {
        "segment_id": f"conv_0001_seg_{idx:04d}",
        "source_file": "0099999_call.wav",
        "speaker_raw": "SPEAKER_00",
        "speaker": "mother",
        "start": start,
        "end": end,
        "text_original": REF_TEXT,
        "verified": True,
        **extra,
    }


def test_exporter_keeps_only_clean_verified_mother_clips(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "0099999_call.wav").write_bytes(_wav(60))
    rows = [
        _row(1, 0, 8),
        _row(2, 9, 12),  # kept, but too short for a reference clip
        _row(3, 13, 19),  # overlaps the son's row 4; no `overlapping` field, as in pilot files
        _row(4, 18, 22, speaker="son", speaker_raw="SPEAKER_01"),
        _row(5, 23, 29, overlapping=True),
        _row(6, 30, 36, verified=False),
        _row(7, 37, 43, text_original=" "),
        _row(8, 44, 45),
        _row(9, 46, 59),
        _row(10, 0, 5, source_file="missing.wav"),
    ]
    out = tmp_path / "curated"
    summary = export_voice_dataset(rows, [audio_dir], out)

    dataset = load_rows([out / "voice_dataset.jsonl"])
    assert [r["segment_id"][-1] for r in dataset] == ["1", "2"]
    assert validate_voice_dataset(dataset)["errors"] == []
    assert summary["rejected"] == {
        "overlapping": 2,
        "other_or_unassigned_speaker": 1,
        "not_verified": 1,
        "no_transcript": 1,
        "too_short": 1,
        "too_long": 1,
        "audio_not_found": 1,
    }
    upload = out / "voice_upload"
    assert sorted(p.name for p in upload.iterdir()) == [
        "mother_ref_01.txt",
        "mother_ref_01.wav",
        "voice_dataset.jsonl",
    ]
    assert (upload / "mother_ref_01.txt").read_text(encoding="utf-8") == REF_TEXT
    with wave.open(str(upload / "mother_ref_01.wav")) as wf:
        assert wf.getnframes() == 8 * 16000
    assert "0099999" not in (upload / "voice_dataset.jsonl").read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_voice_dataset(rows, [audio_dir], out)
    export_voice_dataset(rows[1:2], [audio_dir], out, overwrite=True)
    assert [p.name for p in upload.iterdir()] == ["voice_dataset.jsonl"]


@pytest.fixture
def ipython_stub(monkeypatch) -> None:
    """The notebook imports IPython, which the backend requirements do not install."""
    display = types.ModuleType("IPython.display")
    display.Audio = display.FileLink = display.display = lambda *args, **kwargs: None
    package = types.ModuleType("IPython")
    package.display = display
    monkeypatch.setitem(sys.modules, "IPython", package)
    monkeypatch.setitem(sys.modules, "IPython.display", display)


def _code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # The saved notebook may hold real settings; reset them so tests never download or load a model.
    defaults = {"GDRIVE_LINK": "''", "REFERENCE_CLIP": "''", "LOAD_GPU_TTS_WEIGHTS": "False", "ENABLE_GPU_HTTP_SERVER": "False"}
    for name, value in defaults.items():
        cells[0], count = re.subn(rf"(?m)^{name} = ('[^']*'|\"[^\"]*\"|\w+)", f"{name} = {value}", cells[0])
        assert count == 1, name
    return cells


def _run(cell: str, ns: dict) -> None:
    exec(compile("\n".join(l for l in cell.split("\n") if not l.lstrip().startswith("!")), "cell", "exec"), ns)


def test_notebook_dry_run_uses_real_clips_not_generated_ones(tmp_path: Path, monkeypatch, ipython_stub):
    monkeypatch.chdir(tmp_path)
    cells = _code_cells()
    config = cells[0].replace("RUNTIME = 'auto'", "RUNTIME = 'local'").replace(
        "Path('./data/evaluation/notebook_outputs')", "Path('./data/curated/outputs')"
    )
    refs = tmp_path / "data/curated/voice_upload"
    refs.mkdir(parents=True)
    generated = tmp_path / "data/curated/outputs/audition_mother_ref_01_1.wav"
    generated.parent.mkdir()
    generated.write_bytes(_wav(0.5))

    with pytest.raises(FileNotFoundError):
        _run(config.replace("LOAD_GPU_TTS_WEIGHTS = False", "LOAD_GPU_TTS_WEIGHTS = True"), {})

    (refs / "mother_ref_01.wav").write_bytes(_wav(0.5))
    (refs / "mother_ref_01.txt").write_text(REF_TEXT, encoding="utf-8")
    ns: dict = {}
    _run(config, ns)
    assert [p.stem for p in ns["ref_candidates"]] == ["mother_ref_01"]
    assert ns["REFERENCE_TEXT"] == REF_TEXT
    for cell in cells[1:4]:
        _run(cell, ns)
    ns["BENCHMARK_SENTENCES"] = ns["BENCHMARK_SENTENCES"][:2]
    for cell in cells[5:]:  # cells[4] (4b) needs IPython and only prints in a dry run
        _run(cell, ns)
    assert list(ns["CANDIDATE_REPORTS"]) == ["indicf5"]


def test_notebook_benchmark_records_silent_sentence_and_continues(
    tmp_path: Path, monkeypatch, ipython_stub
):
    monkeypatch.chdir(tmp_path)
    cells = _code_cells()
    ns: dict = {}
    _run(cells[0].replace("RUNTIME = 'auto'", "RUNTIME = 'local'"), ns)
    for cell in cells[1:4]:
        _run(cell, ns)
    ns["BENCHMARK_SENTENCES"] = ns["BENCHMARK_SENTENCES"][:3]
    engine = ns["ENGINES"]["indicf5"]
    real = engine.synthesize

    def _synthesize(text, **kwargs):
        if text == ns["BENCHMARK_SENTENCES"][1]["text"]:
            raise ns["NoAudioError"]("no audible audio")
        return real(text, **kwargs)

    engine.synthesize = _synthesize
    for cell in cells[5:]:
        _run(cell, ns)
    report = ns["CANDIDATE_REPORTS"]["indicf5"]
    assert [item["passed"] for item in report["items"]] == [True, False, True]
    assert (report["overall"]["total"], report["overall"]["passed"]) == (3, 2)
    assert report["overall"]["avg_duration_sec"] > 0.5


def test_notebook_worker_passes_transcript_and_reports_errors(tmp_path: Path, monkeypatch):
    """Runs the real worker script against stub torch/transformers/soundfile modules."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "torch.py").write_text(
        "class cuda:\n    is_available = staticmethod(lambda: True)\n", encoding="utf-8"
    )
    (stubs / "transformers.py").write_text(
        "import numpy as np\n"
        "class AutoModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *a, **k): print('noisy library output'); return cls()\n"
        "    def to(self, device): return self\n"
        "    def __call__(self, text, ref_audio_path, ref_text):\n"
        "        print('more noise')\n"
        f"        assert ref_text == {REF_TEXT!r}, 'wrong transcript'\n"
        "        self.calls = getattr(self, 'calls', 0) + 1\n"
        "        if text == 'empty' or (text == 'flaky' and self.calls % 2): return np.zeros(0, dtype=np.float32)\n"
        "        return np.full(2400, 16384, dtype=np.int16)\n",
        encoding="utf-8",
    )
    (stubs / "soundfile.py").write_text(
        "import wave\n"
        "def write(path, data, rate, subtype):\n"
        "    with wave.open(path, 'wb') as w:\n"
        "        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)\n"
        "        w.writeframes((data * 32767).astype('<i2').tobytes())\n",
        encoding="utf-8",
    )
    ns: dict = {"LOAD_GPU_TTS_WEIGHTS": False, "ENABLE_GPU_HTTP_SERVER": False, "RUNTIME": "local", "CANDIDATE_MODELS": [], "Path": Path, "json": json}
    import os

    ns["os"] = os
    source = _code_cells()[3]
    # The worker drops PYTHONPATH, so make the stubs importable from the script itself.
    source = source.replace("import json, os, sys\n", f"import json, os, sys\nsys.path.insert(0, {str(stubs)!r})\n")
    _run(source, ns)

    worker = ns["IndicF5Worker"](sys.executable, None)
    try:
        wav = worker.synthesize("வணக்கம்", _wav(0.5), REF_TEXT)
        with wave.open(io.BytesIO(wav)) as wf:
            assert wf.getframerate() == 24000
            assert abs(struct.unpack("<h", wf.readframes(1))[0] - 16384) < 3
        with pytest.raises(RuntimeError, match="wrong transcript"):
            worker.synthesize("வணக்கம்", _wav(0.5), "different words")
        with pytest.raises(ns["NoAudioError"], match="no audible audio"):
            worker.synthesize("empty", _wav(0.5), REF_TEXT)
        for _ in range(2):  # at least one of these starts on an empty result and must retry
            assert worker.synthesize("flaky", _wav(0.5), REF_TEXT)
        assert worker.synthesize("மீண்டும்", _wav(0.5), REF_TEXT)
    finally:
        worker.proc.terminate()
        worker.proc.wait()

    (stubs / "torch.py").write_text(
        "class cuda:\n    is_available = staticmethod(lambda: False)\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        ns["IndicF5Worker"](sys.executable, None)


def test_exporter_names_and_replaces_clips_by_speaker(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "0099999_call.wav").write_bytes(_wav(30))
    rows = [_row(1, 0, 8, speaker="sister"), _row(2, 9, 17)]
    out = tmp_path / "curated"
    upload = out / "voice_upload"
    upload.mkdir(parents=True)
    (upload / "notes.txt").write_text("keep", encoding="utf-8")
    for _ in range(2):
        export_voice_dataset(rows, [audio_dir], out, speaker="sister", overwrite=True)
    assert {p.name for p in upload.iterdir()} == {
        "sister_ref_01.wav", "sister_ref_01.txt", "voice_dataset.jsonl", "notes.txt",
    }  # fmt: skip
    export_voice_dataset(
        rows, [audio_dir], tmp_path / "b", speaker="sister", ref_prefix="akka_ref"
    )
    assert (tmp_path / "b/voice_upload/akka_ref_01.wav").exists()
    with pytest.raises(ValueError, match="Invalid reference prefix"):
        export_voice_dataset(rows, [audio_dir], tmp_path / "c", ref_prefix="../*")


def test_tts_notebook_uses_only_the_chosen_persona(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for persona in ("mother", "sister"):
        upload = tmp_path / "data/curated" / persona / "voice_upload"
        upload.mkdir(parents=True)
        (upload / f"{persona}_ref_01.wav").write_bytes(_wav(0.5))
        (upload / f"{persona}_ref_01.txt").write_text(REF_TEXT, encoding="utf-8")
        row = {"speaker": persona, "verified": True, "duration_sec": 60.0}
        (upload / "voice_dataset.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    cells = _code_cells()
    config = cells[0].replace("RUNTIME = 'auto'", "RUNTIME = 'local'")
    ns: dict = {}
    _run(config.replace("PERSONA_ID = 'mother'", "PERSONA_ID = 'sister'"), ns)
    _run(cells[1], ns)
    assert [p.stem for p in ns["ref_candidates"]] == ["sister_ref_01"]
    assert ns["DATASET_METRICS"]["sister_clean_minutes"] == 1.0
    assert ns["BASE_OUT"].name == "sister"


def _batch_config(tmp_path: Path, persona: str) -> dict:
    """Run the batch notebook's persona and path cells with /kaggle mapped to a temporary folder."""
    nb = json.loads(
        (NOTEBOOK.parent / "02_batch_transcription.ipynb").read_text(encoding="utf-8")
    )
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][:3]
    ns: dict = {}
    for cell in cells:
        cell = re.sub(r"(?m)^PERSONA_ID = '\w+'", f"PERSONA_ID = {persona!r}", cell)
        cell = re.sub(r"GDRIVE_FILE_ID = '[^']*'", "GDRIVE_FILE_ID = ''", cell)
        cell = re.sub(r"(?m)^(\s+)!pip.*$", r"\1pass", cell)
        _run(cell.replace("/kaggle/", f"{tmp_path.as_posix()}/kaggle/"), ns)
    return ns


def test_batch_notebook_never_mixes_two_personas(tmp_path: Path):
    inputs = tmp_path / "kaggle/input"
    for persona in ("mother", "sister"):
        folder = inputs / f"{persona}-calls" / "part_01"
        folder.mkdir(parents=True)
        (folder / f"{persona}.wav").write_bytes(_wav(0.5))
        (folder / "persona.json").write_text(json.dumps({"persona": persona}), encoding="utf-8")
    for persona in ("mother", "sister"):
        ns = _batch_config(tmp_path, persona)
        assert [p.name for p in ns["wav_files"]] == [f"{persona}.wav"]
        assert ns["OUT_DIR"].name == f"transcripts_{persona}"

    (inputs / "sister-calls/part_01/persona.json").write_text('{"persona": "mother"}', encoding="utf-8")
    with pytest.raises(AssertionError, match="dataset holds"):
        _batch_config(tmp_path, "sister")
