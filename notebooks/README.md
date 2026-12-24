# GPU Notebooks (Google Colab + Kaggle)

Heavy GPU workloads run here on private storage: a private Google Drive folder on Colab, or private datasets on Kaggle (never commit audio or transcripts to Git).

Both Colab and Kaggle run Python 3.13, which `pyannote.audio` 3.x, `ctranslate2`, and AI4Bharat NeMo do not support cleanly. Each notebook installs isolated environments under `/tmp` using `uv` (Python 3.11 for `pyannote + faster-whisper`, Python 3.10 for AI4Bharat `IndicConformer` NeMo). No kernel restart is needed.

## Phase 1 Notebooks
- **`01_pilot_diarization_dual_asr_colab.ipynb`** — Dedicated **Google Colab** notebook running `pyannote/speaker-diarization-3.1` (`num_speakers=2`) + `faster-whisper` + AI4Bharat `IndicConformer` (NeMo) in one notebook.
- **`01_pilot_diarization_dual_asr_kaggle.ipynb`** — Dedicated **Kaggle** notebook running `pyannote/speaker-diarization-3.1` (`num_speakers=2`) + `faster-whisper` + AI4Bharat `IndicConformer` (NeMo) in one notebook.
- **`02_batch_transcription.ipynb`** — Full 10+ hour resumable batch diarization + overlap flagging + winning ASR model (`whisper`, `indic`, or `both`) for both Colab and Kaggle (`RUNTIME = 'auto'`).

## Planned Notebooks
- `03_tts_voice_evaluation.ipynb` — Evaluate `IndicF5` / `Indic-Speak` on Tamil, English, and mixed sentences.
- `04_lora_finetuning.ipynb` — Optional QLoRA experiment on verified mother-only conversation pairs.
