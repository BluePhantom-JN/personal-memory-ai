# Mother AI — Audio Validator Subproject

Lightweight local web app (`127.0.0.1:8010`) for reviewing, playing back, naming speakers, and verifying transcripts after a Phase 1 **Kaggle** or **Google Colab** dual-ASR run.

## Features
- **Play audio segments:** Slices the exact `[start, end]` turn (with `0.25s` padding) directly from local 16 kHz WAV files using Python's built-in `wave` module. Includes playback speed control (`0.75x / 1x / 1.25x / 1.5x`).
- **Create & assign speaker names:** Starts with `mother` and `son` presets; add custom names (e.g., `Appa`, `Sister`) saved to `speakers.json`.
- **Per-recording speaker mapping:** Assign `SPEAKER_00` / `SPEAKER_01` → speaker name per recording with sample playback and one-click **Apply Mapping to Recording** (saved to `speaker_mappings.json`).
- **Individual turn overrides:** Override any segment's speaker dropdown if diarization swapped a turn.
- **Dual ASR comparison:** Displays `whisper_text` and `indic_text` side by side with **Use Whisper** / **Use Indic** buttons to populate `text_original`.
- **Auto-save to JSONL:** Saves edits immediately to `*_verified.jsonl` in the same folder as the input JSONL (leaving the raw comparison JSONL untouched).

## Prerequisites
Uses only packages already in `backend/requirements-core.txt` (`fastapi`, `uvicorn`, `pydantic`) plus the Python standard library. No extra install needed.

## How to Run (PowerShell)
```powershell
# Place your Kaggle/Colab output JSONL under data/intermediate/pilot_outputs/
python tools/audio_validator/app.py
```
Then open **`http://127.0.0.1:8010`** in your browser.

### Optional CLI Flags
```powershell
# Point to a specific JSONL file or extra audio directory
python tools/audio_validator/app.py `
  --jsonl data/intermediate/pilot_outputs/pilot_asr_comparison.jsonl `
  --audio-dir data/intermediate/pilot_audio `
  --port 8010
```

## Outputs Written
All files stay inside your gitignored `data/intermediate/...` folder:
- `pilot_asr_verified.jsonl` — updated segments with `speaker`, `text_original`, and `verified`
- `speakers.json` — saved roster of preset + custom speaker names
- `speaker_mappings.json` — per-recording `SPEAKER_00` / `SPEAKER_01` mappings

## Privacy
Binds exclusively to `127.0.0.1`. Audio and transcripts never leave your laptop.
