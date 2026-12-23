# Google Colab Notebooks

Heavy GPU workloads run here using a private Google Drive folder (never commit audio or transcripts to Git).

Planned notebooks:
1. `01_pilot_diarization_and_dual_asr.ipynb` — `pyannote.audio` (`num_speakers=2`) + `faster-whisper` vs. AI4Bharat Indic ASR comparison on a 30–60 min `.mp3` pilot set.
2. `02_batch_transcription.ipynb` — Full 10+ hour processing using the winning ASR model.
3. `03_tts_voice_evaluation.ipynb` — Evaluate `IndicF5` / `Indic-Speak` on Tamil, English, and mixed sentences.
4. `04_lora_finetuning.ipynb` — Optional QLoRA experiment on verified mother-only conversation pairs.
