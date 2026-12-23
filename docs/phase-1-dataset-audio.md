# Phase 1 — Dataset Engineering & Audio Pipeline

**Timeline:** Weeks 1–2  
**Goal:** Produce a verified, speaker-labelled Tamil/English dataset v1 starting from a **30–60 minute pilot** before processing all 10+ hours.

---

## Architecture

```mermaid
flowchart LR
    RAW[".mp3 calls<br/>(data/raw/audio/calls/)"] --> INV["inventory.py<br/>(Hash, duration, bitrate,<br/>clipping/noise check)"]
    INV --> NORM["audio_processor.py<br/>(FFmpeg: 16 kHz mono<br/>16-bit PCM WAV)"]
    NORM -->|"30-60 min pilot<br/>(Private Drive)"| DIAR["Colab: pyannote.audio<br/>(num_speakers=2)"]
    DIAR --> SPLIT["Speech Segments"]
    SPLIT --> W["faster-whisper<br/>(Multilingual)"]
    SPLIT --> I["AI4Bharat Indic ASR<br/>(Tamil-focused)"]
    W --> CMP["Transcript Comparison<br/>& WER Check"]
    I --> CMP
    CMP --> REV["Manual Verification<br/>& Speaker Mapping"]
    TXT["WhatsApp .txt<br/>(data/raw/text/whatsapp/)"] --> PARSE["text_processor.py"]
    REV --> CUR["data/curated/*.jsonl"]
    PARSE --> CUR
```

## How It Works

### 1. Local CPU Preparation
- **Read-only inventory:** Scans `data/raw/audio/` and `data/raw/text/`, records SHA-256 hash, file size, sample rate, codec, duration, and basic clipping/silence flags. Originals are never modified.
- **FFmpeg normalization:** Converts every `.mp3` to:
  ```bash
  ffmpeg -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le output.wav
  ```
  Saves output under `data/intermediate/normalized_audio/`. Avoid aggressive noise reduction so voice characteristics remain intact.
- **WhatsApp `.txt` parser:** Extracts timestamp, sender, message text, detects language (`ta` / `en` / `ta-en`), maps sender names to `mother` / `son`, and outputs standard conversation JSONL.

### 2. Google Colab GPU Pipeline (`01_pilot_diarization_and_dual_asr.ipynb`)
- Runs `pyannote.audio` with `num_speakers=2` on the 30–60 min pilot WAVs.
- Segments speech by speaker turn and timestamps.
- Runs **two ASR models** on the exact same segments:
  1. `faster-whisper` (multilingual baseline, handles Tamil-English code-switching)
  2. AI4Bharat `IndicConformer` / `Indic-Transcribe` (Tamil accuracy benchmark)
- Exports side-by-side comparison JSONL (`whisper_text` vs. `indic_text`) back to local.

### 3. Manual Verification & Speaker Mapping
- Map `SPEAKER_00` / `SPEAKER_01` per recording:
  ```json
  { "speaker_mapping": { "SPEAKER_00": "mother", "SPEAKER_01": "son" } }
  ```
- Correct pilot transcripts while always keeping `text_original` untouched (Tamil stays Tamil; English stays English).
- Choose the winning ASR model based on Tamil-English WER/CER.

### 4. Full-Batch Processing & Curated Datasets
Run winning ASR on remaining 9+ hours in Colab (`02_batch_transcription.ipynb`) and produce four separate JSONL files under `data/curated/`:
- `conversations.jsonl` — verified mother-son conversation pairs
- `speaker_segments.jsonl` — timestamped speaker turns
- `memories.jsonl` — categorized real experiences (`career`, `family`, `advice`, etc.)
- `voice_dataset.jsonl` — clean, non-overlapping mother-only clips (measure actual usable minutes)

## Audio Preparation Timeline (10+ Hours)

| Step | Scope | Effort |
| :--- | :--- | :--- |
| Inventory & backup | All `.mp3` + `.txt` | 0.5–1 day |
| FFmpeg normalization & quality scan | All 10+ hrs (automated) | 0.5 day |
| Pilot diarization (Colab) | 30–60 min sample | 0.5–1 day |
| Pilot dual-ASR & manual review | Compare, map speakers, verify | 2–3 days |
| Full batch ASR + diarization (Colab) | Remaining 9+ hrs | 1–2 days compute |
| Prioritized transcript verification | Key memories + clean voice clips | 5–10 days (part-time) |
| Voice subset filtering | Non-overlapping mother-only clips | 1–2 days |

## Deliverables & Exit Criteria
- `backend/app/ingestion/inventory.py`
- `backend/app/ingestion/audio_processor.py`
- `backend/app/ingestion/text_processor.py`
- `backend/app/ingestion/dataset_validator.py`
- `notebooks/01_pilot_diarization_and_dual_asr.ipynb`
- Verified 30–60 min gold pilot + draft full dataset + actual usable voice-minutes report.
