# Phase 1 — Step-by-Step Processing Guide

Operational walkthrough for processing raw `.mp3` call recordings and WhatsApp `.txt` exports into verified, speaker-labelled datasets for Mother AI.

See [phase-1-dataset-audio.md](phase-1-dataset-audio.md) for the high-level architecture and exit criteria.

---

> **Two personas:** staging uploads with `subset_selector.py`, and the commands for `sister`, are in [personas.md](personas.md). The commands here are for `mother`. The pilot files named below are now archived under `data/archive/`.

## Step 0 — Stage Raw Data (Read-Only)

Copy your original files without modifying them:
- `.mp3` call recordings → `data/raw/audio/calls/`
- WhatsApp `.txt` exports → `data/raw/text/whatsapp/`

> **Privacy Rule:** Keep `data/raw/` strictly read-only. Never commit anything under `data/`, `.env`, or model weights.

---

## Step 1 — Inventory & Normalize `.mp3` Audio (Local CPU)

Convert every `.mp3` into `16 kHz`, mono, `16-bit PCM WAV` (the format required by `pyannote.audio` and ASR models). Aggressive noise reduction is intentionally skipped so voice characteristics remain intact.

**Script:** [audio_processor.py](../backend/app/ingestion/audio_processor.py)

Under the hood, FFmpeg runs:
```bash
ffmpeg -n -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le output.wav
```

### Run (PowerShell)
```powershell
$env:PYTHONPATH="backend"

# 1a. Optional: read-only inventory (SHA-256 hash, duration, codec, duplicate detection)
python -m app.ingestion.inventory

# 1b. Normalize all audio + stage a clean ~45-minute pilot subset for Colab
python -m app.ingestion.audio_processor --pilot-minutes 45
```

### Outputs
| Path | Purpose |
| :--- | :--- |
| `data/intermediate/inventory.json` | Full per-file inventory with hashes and metadata |
| `data/intermediate/inventory_summary.json` | Aggregate file counts and durations |
| `data/intermediate/normalized_audio/*.wav` | All normalized 16 kHz mono 16-bit PCM WAVs |
| `data/intermediate/normalization_report.json` | `normalized` / `skipped` / `error` status per file |
| `data/intermediate/audio_quality.json` | Duration, `peak_dbfs`, `rms_dbfs`, `clipping_ratio`, flags (`very_quiet`, `high_clipping`) |
| `data/intermediate/pilot_audio/` | Cleanest unflagged pilot WAVs (~45 min) for Colab |
| `data/intermediate/pilot_audio/pilot_manifest.json` | List of selected pilot files and durations |

### Quick Verification
- Confirm `normalization_report.json` shows no unexpected `"error"` entries.
- Confirm `pilot_audio/` contains 30–60 minutes of clean audio.

---

## Step 2 — 2-Speaker Diarization & Dual ASR Benchmark (Google Colab GPU)

Heavy ML runs on a Google Colab GPU (`T4` / `L4` / `A100`), keeping your local CPU free.

**Notebook:** [01_pilot_diarization_dual_asr_colab.ipynb](../notebooks/01_pilot_diarization_dual_asr_colab.ipynb) (or [01_pilot_diarization_dual_asr_kaggle.ipynb](../notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb) for Kaggle)

### Setup
1. Upload `data/intermediate/pilot_audio/*.wav` to a **private** Google Drive folder:
   `MyDrive/mother_ai/pilot_audio`
2. Open `notebooks/01_pilot_diarization_dual_asr_colab.ipynb` in Google Colab and select a **GPU runtime**.
3. On Hugging Face, accept the terms for:
   - `pyannote/speaker-diarization-3.1`
   - `ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large` (for the second ASR model)
4. Add your Hugging Face token as a Colab Secret named **`HF_TOKEN`**.
5. In Cell 1, set:
   - `WHISPER_MODEL_SIZE = 'large-v3'` (switch to `'medium'` if VRAM is tight on a T4)
   - `ENABLE_INDIC_ASR = True` (once you accept AI4Bharat model terms)

### What the Notebook Does
1. **Diarization (`pyannote/speaker-diarization-3.1`):**
   - Runs with `NUM_SPEAKERS = 2` (you + mother).
   - Drops micro-turns shorter than `0.35s`.
   - Merges consecutive turns by the same speaker when the gap is `≤ 0.4s`.
2. **Model 1 — `faster-whisper` (multilingual baseline):**
   - Transcribes each speaker turn clip (passed as a `float32` NumPy array).
   - Handles Tamil–English code-switching well.
3. **Model 2 — AI4Bharat Indic ASR (Tamil benchmark):**
   - Transcribes the exact same speaker turn clips using `ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large` (when `ENABLE_INDIC_ASR = True`).

### Output
`MyDrive/mother_ai/pilot_outputs/pilot_asr_comparison.jsonl`

Each line contains:
```json
{
  "conversation_id": "conv_0001",
  "segment_id": "conv_0001_seg_0001",
  "source_file": "example_call.wav",
  "speaker_raw": "SPEAKER_00",
  "speaker": "",
  "start": 1.25,
  "end": 5.80,
  "detected_language": "ta",
  "whisper_text": "...",
  "indic_text": "...",
  "text_original": "",
  "verified": false
}
```

---

## Step 3 — Manual Verification, Speaker Mapping & Model Selection

Download `pilot_asr_comparison.jsonl` from Google Drive and verify a **50–100 turn** gold pilot subset (or the full 30–60 min pilot).

### 3a. Map Speakers Per Recording
Listen to a few segments for each `source_file` / `conversation_id` and map raw labels to real speakers:
```json
{ "speaker_mapping": { "SPEAKER_00": "mother", "SPEAKER_01": "son" } }
```
> **Important:** `SPEAKER_00` is assigned per recording and can flip between files. Always verify the mapping for each `source_file`.

Fill `"speaker"` with `"mother"` or `"son"` on each verified row.

### 3b. Verify `text_original`
- Listen to each clip and compare `whisper_text` vs. `indic_text`.
- Enter the accurate verbatim transcript in `text_original`.
- **Keep original languages untouched:** Tamil stays in Tamil; English stays in English. Do not translate.
- Never overwrite verified `text_original` later in the pipeline.
- Mark the row `"verified": true`.

### 3c. Score Both ASR Models (WER / CER)
1. Re-upload the verified `pilot_asr_comparison.jsonl` to `MyDrive/mother_ai/pilot_outputs/`.
2. Run **section 5** (`# 5. Score Whisper vs AI4Bharat IndicConformer (WER / CER)`) of `01_pilot_diarization_dual_asr_colab.ipynb`.
3. It uses `jiwer` to report:
   - `Whisper WER` and `CER`
   - `Indic WER` and `CER` (if `indic_text` is populated)
4. Choose the winning ASR model for the full batch (pay special attention to Tamil–English code-switched turns).

---

## Step 4 — Full-Batch Processing (Text + Audio)

### 4a. Process WhatsApp `.txt` Exports (Local CPU)

**Script:** [text_processor.py](../backend/app/ingestion/text_processor.py)

```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.text_processor --out-dir data/curated/mother --mother-name "<exact sender name>" --son-name "<your exact sender name>"
```
Replace `"Amma"` and `"Aravind"` with the **exact sender names** used in your WhatsApp `.txt` export. The script warns if a chat has no messages labelled `mother`.

What it handles automatically:
- Both Android (`DD/MM/YY, HH:MM - Sender: Message`) and iOS (`[DD/MM/YY, HH:MM:SS] Sender: Message`) formats.
- Multiline messages and UTF-8 / Tamil script.
- Filtering system noise (`<media omitted>`, deleted messages, encryption banner).
- Lightweight language detection (`ta`, `en`, `ta-en`, `unknown`).
- Mapping senders to `mother` / `son`, preserving `text_original`, and setting `verified: true`.

**Outputs:**
- `data/curated/<persona>/whatsapp_conversations.jsonl`
- `data/curated/<persona>/whatsapp_segments.jsonl`

### 4b. Process Remaining Full-Batch Audio (Google Colab GPU)
1. Upload the remaining files from `data/intermediate/normalized_audio/*.wav` (already normalized in Step 1) to a private Google Drive folder.
2. Run 2-speaker diarization (`num_speakers=2`) + the **winning ASR model** selected in Step 3c across the remaining 9+ hours.
   Use [02_batch_transcription.ipynb](../notebooks/02_batch_transcription.ipynb) on Kaggle. Batch IDs start with `batch_conv_`, so they never clash with the pilot's `conv_` IDs. To avoid transcribing pilot calls again, create a skip list and add it to the private Kaggle Dataset next to the WAVs:
   ```powershell
   python -m app.ingestion.transcript_exporter --input "<path to the archived pilot_asr_verified.jsonl>" --skip-list data/intermediate/transcripts/mother/skip_files.txt
   ```
   It contains call filenames (phone numbers), so keep it private. Names must match the uploaded WAVs; if you rename the uploads, leave the pilot calls out of the upload instead.
3. Download the resulting JSONL outputs locally under `data/intermediate/transcripts/<persona>/`.

### 4c. Prioritized Manual Verification & Curated Datasets
Rather than exhaustively editing all 10+ hours at once, prioritize:
1. Key life memories, advice, and family stories.
2. Clean, non-overlapping `mother`-only clips (for voice cloning in Phase 4).

**Script:** [transcript_exporter.py](../backend/app/ingestion/transcript_exporter.py) turns the Audio Validator's verified files into the Phase 2 input:

```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.transcript_exporter --input data/intermediate/transcripts/mother/batch_transcripts_verified.jsonl --out-dir data/curated/mother --overwrite
```

```mermaid
flowchart LR
    PV["pilot_asr_verified.jsonl"] --> EX["transcript_exporter.py"]
    BV["batch_transcripts_verified.jsonl"] --> EX
    EX --> OUT["speaker_segments.jsonl +<br/>conversations.jsonl"]
    OUT --> LOAD["app.memory.loader<br/>(Phase 2)"]
```

- Exports only turns that are verified, not rejected, transcribed, and assigned to a speaker. Raw ASR text is never used.
- Partly reviewed calls are exported with `verified: false` on the conversation. Review important calls completely, because unreviewed turns are missing from the search context.
- If a recording is in both files, the copy with the most verified turns is kept.
- `--input` (repeatable) and `--out-dir` change the paths. `--overwrite` replaces the previous export, including manual edits to those two files.
- The call date and time are read from recording names ending in `_YYYYMMDDHHMMSS`; otherwise they are empty.

Curated files under `data/curated/` (`memories.jsonl` is still written by hand and is optional; `voice_dataset.jsonl` comes from `app.voice.dataset_exporter`):

| File | Contents |
| :--- | :--- |
| `conversations.jsonl` | Verified mother–son conversation pairs |
| `speaker_segments.jsonl` | Timestamped speaker turns (`conversation_id`, `segment_id`, `speaker`, `text_original`, `start`, `end`, `language`, `verified`) |
| `memories.jsonl` | Categorized real experiences (`memory_id`, `category`, `description`, `memory_type`) |
| `voice_dataset.jsonl` | Clean, non-overlapping `mother`-only clips (`source_file`, `speaker`, `start`, `end`, `text_original`, `overlapping`) |

### 4d. Validate Curated Datasets (Local CPU)

**Script:** [dataset_validator.py](../backend/app/ingestion/dataset_validator.py)

```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.dataset_validator
```

Checks:
- Required fields on every JSONL row
- Timestamp validity (`end > start`)
- Valid `language` tags (`ta`, `en`, `ta-en`, `unknown`)
- Valid `memory_type` values (`verified`, `derived`, `uncertain`, `generated`, `recorded`)
- Verified counts & ratio per segment file
- Total clean non-overlapping `mother`-only voice seconds and minutes
