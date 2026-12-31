# GPU Notebooks (Google Colab + Kaggle)

Heavy GPU workloads run here on private storage: a private Google Drive folder on Colab, or private datasets on Kaggle (never commit audio or transcripts to Git).

Both Colab and Kaggle run Python 3.13, which `pyannote.audio` 3.x, `ctranslate2`, and AI4Bharat NeMo do not support cleanly. Each notebook installs isolated environments under `/tmp` using `uv` (Python 3.11 for `pyannote + faster-whisper`, Python 3.10 for AI4Bharat `IndicConformer` NeMo). No kernel restart is needed.

## Phase 1 Notebooks
- **`01_pilot_diarization_dual_asr_colab.ipynb`** — Dedicated **Google Colab** notebook running `pyannote/speaker-diarization-3.1` (`num_speakers=2`) + `faster-whisper` + AI4Bharat `IndicConformer` (NeMo) in one notebook.
- **`01_pilot_diarization_dual_asr_kaggle.ipynb`** — Dedicated **Kaggle** notebook running `pyannote/speaker-diarization-3.1` (`num_speakers=2`) + `faster-whisper` + AI4Bharat `IndicConformer` (NeMo) in one notebook.
- **`02_batch_transcription.ipynb`** — Dedicated **Kaggle (`GPU T4 x2`)** full 10+ hour resumable batch diarization (`pyannote.audio`, `num_speakers=2`) + overlap flagging + AI4Bharat `IndicConformer` (NeMo) Tamil ASR with real-time `tqdm` progress bars. Runs one worker per GPU (`NUM_GPUS = 'auto'`) and transcribes `INDIC_BATCH_SIZE = 8` clips at a time. Set `PERSONA_ID` (`mother` / `sister`) in the first code cell; outputs go to `/kaggle/working/transcripts_<persona>/`, and `persona.json` files in the dataset keep the two apart. IDs start with `batch_conv_`. Files listed in an optional `skip_files.txt` in the dataset are skipped.

## Phase 4 Notebooks
- **`03_tts_voice_evaluation.ipynb`** — Colab & Kaggle (`RUNTIME = 'auto'`) multilingual TTS evaluation and optional GPU TTS HTTP server.
  - **Code-first synthetic mode (`USE_SYNTHETIC_FIXTURES = True`):** Auto-generates a synthetic 16 kHz mono PCM WAV reference clip and synthetic `voice_dataset.jsonl` when no curated dataset/reference clip is mounted yet.
  - **One persona per run:** `PERSONA_ID` in Cell 1 selects `<persona>_ref_*.wav` clips and a separate output folder.
  - **Clean single-speaker dataset measurement:** Filters `voice_dataset.jsonl` strictly to `speaker == PERSONA_ID`, `verified != False`, `overlapping == False`, `noisy == False`, and `clipped == False`.
  - **Model policy:** Explicitly excludes **XTTS-v2** (no Tamil support) and evaluates **IndicF5** and **Indic-Speak** (with a pluggable acoustic dry-run fallback when GPU weights aren't loaded) on the fixed 36-sentence benchmark (`12 ta`, `12 en`, `12 ta-en`) across all 6 rubric dimensions.
  - **AI-generated labelling:** Tags every generated WAV sidecar JSON and `tts_evaluation_report.json` with `ai_generated: true`, `ai_generated_label: "AI-generated"`, and `memory_type: "generated"`.
  - **Optional GPU HTTP endpoint:** Set `ENABLE_GPU_HTTP_SERVER = True` to launch FastAPI (`POST /synthesize`) behind an `ngrok` (fixed URL with `NGROK_DOMAIN`, needs the `NGROK_AUTHTOKEN` secret) or `cloudflared` tunnel and pass `<tunnel-url>/synthesize` as `VOICE_TTS_COLAB_URL` to the local backend.

## Planned Notebooks
- `04_lora_finetuning.ipynb` — Optional QLoRA experiment on verified mother-only conversation pairs.
