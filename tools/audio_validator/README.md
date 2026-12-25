# Mother AI — Audio Validator Subproject

Fast, keyboard-first local web app (`127.0.0.1:8010`) for reviewing, playing back, naming speakers, and verifying transcripts after a Phase 1 **Kaggle** or **Google Colab** pilot or full-batch ASR run.

## Features
- **Focus Mode & Paginated List Mode:**
  - **Focus Mode (default):** Reviews one unverified segment at a time across a single file or all recordings, with **auto-play** and background **audio preloading** of upcoming clips so transitions are instant.
  - **List Mode:** Fast paginated view (`20` segments per page) powered by a single shared sticky audio player (eliminating heavy multi-player DOM lag).
- **One-Key & One-Click Shortcuts (Focus Mode):**
  - `Space` / `P`: Play / Pause · `R`: Replay · `←` / `→` (`K` / `J`): Prev / Next
  - `1`: Use Whisper & Verify + Next · `2`: Use IndicConformer & Verify + Next
  - `E`: Copy best ASR draft into editor & focus · `Ctrl+Enter` / `V`: Verify & Next
  - `S`: Quick-toggle speaker (`mother` ↔ `son`) · Clickable speaker pills directly on each card
- **Effortless Per-Recording Speaker Mapping:**
  - One-click **`00=mother · 01=son`**, **`00=son · 01=mother`**, and **`Swap`** presets, plus smart sample selection (prefers clear non-overlapping 1.2–6.5s turns with text preview) and cycling through multiple samples.
- **Word-Level ASR Diff & Batch Support:**
  - Highlights word differences between `whisper_text` and `indic_text` (or shows clean full-width `Indic-only` layout for `batch_transcripts.jsonl`), plus overlap filtering (`Non-overlapping` / `Overlapping only`) and optional **Fill blank drafts** helper.
- **Fast Caching & Atomic Auto-Save:**
  - Slices `[start, end]` WAV clips in memory with bounded LRU caching + `O(1)` segment indexing + cached-line atomic JSONL saves (`*_verified.jsonl`) that skip no-op writes.

## Prerequisites
Uses only packages already in `backend/requirements-core.txt` (`fastapi`, `uvicorn`, `pydantic`) plus the Python standard library. No extra install needed.

## How to Run (PowerShell)
```powershell
# Place your Kaggle/Colab output JSONL under data/intermediate/pilot_outputs/ or transcripts/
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
- `pilot_asr_verified.jsonl` (or `*_verified.jsonl`) — updated segments with `speaker`, `text_original`, and `verified`
- `speakers.json` — saved roster of preset + custom speaker names
- `speaker_mappings.json` — per-recording `SPEAKER_00` / `SPEAKER_01` mappings

## Privacy
Binds exclusively to `127.0.0.1`. Audio and transcripts never leave your laptop.
