# Phase 1 — Dataset Engineering & Audio Pipeline

**Timeline:** Weeks 1–2  
**Goal:** Produce a verified, speaker-labelled Tamil/English dataset v1 starting from a **30–60 minute pilot** before processing all 10+ hours.  
**Supported GPU Runtimes:** **Google Colab** and **Kaggle** (dedicated notebooks, both running `faster-whisper` + AI4Bharat `IndicConformer`).

---

> **Two personas:** staging uploads with `subset_selector.py`, and the commands for `sister`, are in [personas.md](personas.md). The commands here are for `mother`. The pilot files named below are now archived under `data/archive/`.

## Architecture

```mermaid
flowchart LR
    RAW[".mp3 calls<br/>(data/raw/audio/calls/)"] --> INV["inventory.py<br/>(Hash, duration, bitrate,<br/>clipping/noise check)"]
    INV --> NORM["audio_processor.py<br/>(FFmpeg: 16 kHz mono<br/>16-bit PCM WAV)"]
    NORM -->|"30-60 min pilot<br/>(Private Drive / Kaggle Dataset)"| DIAR["Colab or Kaggle GPU:<br/>pyannote.audio<br/>(num_speakers=2)"]
    DIAR --> SPLIT["Speech Segments"]
    SPLIT --> W["faster-whisper<br/>(Python 3.11 /tmp/asrenv)"]
    SPLIT --> I["AI4Bharat IndicConformer<br/>(Python 3.10 /tmp/nemoenv)"]
    W --> CMP["pilot_asr_comparison.jsonl"]
    I --> CMP
    CMP --> VAL["Local Audio Validator Subproject<br/>(tools/audio_validator)<br/>Play audio + Name speakers + Verify"]
    TXT["WhatsApp .txt<br/>(data/raw/text/whatsapp/)"] --> PARSE["text_processor.py"]
    VAL --> CUR["data/curated/&lt;persona&gt;/*.jsonl"]
    PARSE --> CUR
```

## Colab vs. Kaggle Comparison

| Feature | Google Colab | Kaggle |
| :--- | :--- | :--- |
| **Dedicated Notebook** | [01_pilot_diarization_dual_asr_colab.ipynb](../notebooks/01_pilot_diarization_dual_asr_colab.ipynb) | [01_pilot_diarization_dual_asr_kaggle.ipynb](../notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb) |
| **Models Included** | `pyannote/speaker-diarization-3.1` + `faster-whisper` + AI4Bharat `IndicConformer` | `pyannote/speaker-diarization-3.1` + `faster-whisper` + AI4Bharat `IndicConformer` |
| **GPU Setting** | `Runtime → Change runtime type → T4 / L4 / A100` | `Settings → Accelerator → GPU T4 x2` |
| **Internet** | On by default | `Settings → Internet → On` (required) |
| **Pilot WAV Input** | Private Google Drive: `MyDrive/mother_ai/pilot_audio/` | Private Kaggle Dataset attached via **Add Input** (`/kaggle/input/...`) |
| **Secret Name** | Colab Secrets (key icon): `HF_TOKEN` | Add-ons → Secrets (attached): `HF_TOKEN` |
| **Output Location** | `MyDrive/mother_ai/pilot_outputs/` | `/kaggle/working/pilot_outputs/` (Save Version or download) |
| **Python 3.13 Fix** | Isolated `uv` venvs (`/tmp/asrenv` Py3.11 + `/tmp/nemoenv` Py3.10) | Isolated `uv` venvs (`/tmp/asrenv` Py3.11 + `/tmp/nemoenv` Py3.10) |

> **Why two isolated `uv` environments inside each notebook?** Both Colab and Kaggle default to Python 3.13. `pyannote.audio 3.3.2` + `faster-whisper 1.1.1` require `torch==2.5.1` (Python 3.11), while AI4Bharat's NeMo fork requires `torch==2.2.2` (Python 3.10). Keeping them separate prevents dependency conflicts and avoids kernel restarts.

---

## Step-by-Step Processing Guide

### Step 0 — Stage Raw Data (Read-Only)
Copy original files without modifying them:
- `.mp3` call recordings → `data/raw/audio/calls/`
- WhatsApp `.txt` exports → `data/raw/text/whatsapp/`

> **Privacy Rule:** Keep `data/raw/` strictly read-only. Never commit anything under `data/`, `.env`, or model weights. Keep Google Drive folders and Kaggle datasets/notebooks **Private**.

---

### Step 1 — Inventory & Normalize `.mp3` Audio (Local CPU)
Convert every `.mp3` into `16 kHz`, mono, `16-bit PCM WAV` (required by `pyannote.audio`, `faster-whisper`, and `IndicConformer`). Aggressive noise reduction is intentionally skipped so voice characteristics remain intact.

**Script:** [audio_processor.py](../backend/app/ingestion/audio_processor.py)

FFmpeg command run per file:
```bash
ffmpeg -n -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le output.wav
```

**Run in PowerShell:**
```powershell
$env:PYTHONPATH="backend"

# 1a. Optional: read-only inventory (SHA-256 hash, duration, codec, duplicate detection)
python -m app.ingestion.inventory

# 1b. Normalize all audio + stage a clean ~45-minute pilot subset
python -m app.ingestion.audio_processor --pilot-minutes 45
```

**Outputs:**
| Path | Purpose |
| :--- | :--- |
| `data/intermediate/inventory.json` | Full per-file inventory with hashes and metadata |
| `data/intermediate/inventory_summary.json` | Aggregate file counts and durations |
| `data/intermediate/normalized_audio/*.wav` | All normalized 16 kHz mono 16-bit PCM WAVs |
| `data/intermediate/normalization_report.json` | `normalized` / `skipped` / `error` status per file |
| `data/intermediate/audio_quality.json` | Duration, `peak_dbfs`, `rms_dbfs`, `clipping_ratio`, flags (`very_quiet`, `high_clipping`) |
| `data/intermediate/pilot_audio/` | Cleanest unflagged pilot WAVs (~45 min) |
| `data/intermediate/pilot_audio/pilot_manifest.json` | List of selected pilot files and durations |

---

### Step 2 — Run 2-Speaker Diarization + Dual ASR (Colab OR Kaggle GPU)

First, accept the terms for all three gated models on Hugging Face:
1. `pyannote/speaker-diarization-3.1`
2. `pyannote/segmentation-3.0`
3. `ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large`

#### Option A: Google Colab
1. Upload `data/intermediate/pilot_audio/*.wav` to `MyDrive/mother_ai/pilot_audio/`.
2. Open [01_pilot_diarization_dual_asr_colab.ipynb](../notebooks/01_pilot_diarization_dual_asr_colab.ipynb) in Colab.
3. Select a GPU runtime (`T4` / `L4` / `A100`).
4. Add `HF_TOKEN` in **Colab Secrets** (key icon).
5. Run all cells. Download `pilot_asr_comparison.jsonl` and `run_metrics.jsonl` from `MyDrive/mother_ai/pilot_outputs/`.

#### Option B: Kaggle
1. Create a **Private** Kaggle Dataset and upload `data/intermediate/pilot_audio/*.wav`.
2. Open [01_pilot_diarization_dual_asr_kaggle.ipynb](../notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb) in Kaggle (keep the notebook **Private**).
3. Under **Settings**: set Accelerator to `GPU T4 x2` and Internet to **On**.
4. Under **Add Input**: attach your private WAV dataset.
5. Under **Add-ons → Secrets**: create and attach `HF_TOKEN`.
6. Run all cells (or **Save Version → Save & Run All**). Download `pilot_asr_comparison.jsonl` and `run_metrics.jsonl` from `/kaggle/working/pilot_outputs/`.

**What each notebook produces (`pilot_asr_comparison.jsonl`):**
```json
{
  "conversation_id": "conv_0001",
  "segment_id": "conv_0001_seg_0001",
  "source_file": "call_01.wav",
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

### Step 3 — Manual Verification & Speaker Naming (Local Audio Validator)

Place the downloaded `pilot_asr_comparison.jsonl` into `data/intermediate/pilot_outputs/` and launch the local **Audio Validator** subproject ([tools/audio_validator/](../tools/audio_validator/README.md)):

```powershell
# From the repository root
python tools/audio_validator/app.py
```
Open `http://127.0.0.1:8010` in your browser.

**Work through it in two steps** (the same for the pilot and the batch):
1. **Speakers** — confirm who `SPEAKER_00` / `SPEAKER_01` are in each recording. Voice pitch pre-fills a guess.
2. **Text** — start with the **Mother's voice clips** queue, then **All speech over 1s** for memories. Listen, correct `text_original`, and press `Enter`. Tamil stays in Tamil; English stays in English.

Reviews save automatically to `pilot_asr_verified.jsonl` (or `batch_transcripts_verified.jsonl`), with `speaker_mappings.json` and `speakers.json` beside it. See the [validator README](../tools/audio_validator/README.md) for shortcuts.

**Score both ASR models (WER / CER):**
After verifying 50–100 turns, re-upload the verified JSONL to Colab/Kaggle and run the final cell (**Cell 5** in the dedicated notebooks) to compute `jiwer` WER and CER for both **Whisper** and **IndicConformer**. Choose the winning model for the full batch.

---

### Step 4 — Full-Batch Processing (Text + Audio)

#### 4a. WhatsApp `.txt` Exports (Local CPU)
**Script:** [text_processor.py](../backend/app/ingestion/text_processor.py)
```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.text_processor --out-dir data/curated/mother --mother-name "<exact sender name>" --son-name "<your exact sender name>"
```
Use exact sender names, and include only chats with the mother. The script warns if a chat has no messages labelled `mother`. Supports Android and iOS formats, multiline messages, system-noise filtering, script language detection (`ta` / `en` / `ta-en`), and speaker mapping.

**Outputs:**
- `data/curated/<persona>/whatsapp_conversations.jsonl`
- `data/curated/<persona>/whatsapp_segments.jsonl`

#### 4b. Full-Batch Audio (Remaining 9+ Hours on Colab or Kaggle)
1. Upload the files from `data/intermediate/normalized_audio/*.wav` to your private Google Drive folder (`MyDrive/mother_ai/normalized_audio/`) or private Kaggle Dataset.
2. Open [02_batch_transcription.ipynb](../notebooks/02_batch_transcription.ipynb), set `ASR_MODEL` to the winning model from Step 3 (`'whisper'`, `'indic'`, or `'both'`), optionally add a `skip_files.txt` (below), and run all cells (`RESUME = True` checkpoints after every file).
3. Download `batch_transcripts.jsonl` locally under `data/intermediate/transcripts/<persona>/` and run `tools/audio_validator/app.py` to prioritize verifying key memories and clean non-overlapping `mother`-only clips.

**GPU use:** the notebook splits the audio across all visible GPUs and runs one worker on each.

```mermaid
flowchart LR
    W["Pending WAVs"] --> G0["GPU 0 worker"]
    W --> G1["GPU 1 worker"]
    G0 --> M["Merge after each stage"]
    G1 --> M
    M --> O["batch_transcripts.jsonl +<br/>batch_progress.json"]
```

- `NUM_GPUS = 'auto'` uses every GPU; set a number to limit it.
- `INDIC_BATCH_SIZE = 8` transcribes similar-length clips together. The first batch is also transcribed one clip at a time and the number of identical results is printed. Use `1` if they differ in ways that matter.
- If one GPU fails or the run is interrupted, re-run the last pipeline cell: finished work in `transcripts/shards/` is merged and resumed. If you download results before a stage finishes, include the `shards/` folder.

Batch IDs start with `batch_conv_`, so they never clash with the pilot's `conv_` IDs. To avoid transcribing pilot calls again, create a skip list and add it to the private Kaggle Dataset next to the WAVs:
```powershell
python -m app.ingestion.transcript_exporter --input "<path to the archived pilot_asr_verified.jsonl>" --skip-list data/intermediate/transcripts/mother/skip_files.txt
```
It contains call filenames (phone numbers), so keep it private. Names must match the uploaded WAVs; if you rename the uploads, leave the pilot calls out of the upload instead.

#### 4c. Curated Datasets (`data/curated/<persona>/*.jsonl`)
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

**Curated files:**
- `conversations.jsonl` — verified mother–son conversation pairs
- `speaker_segments.jsonl` — timestamped speaker turns
- `memories.jsonl` — categorized real experiences (`career`, `family`, `advice`, etc.)
- `voice_dataset.jsonl` — clean, non-overlapping `mother`-only clips (measure actual usable minutes)

#### 4d. Validate Curated Datasets (Local CPU)
**Script:** [dataset_validator.py](../backend/app/ingestion/dataset_validator.py)
```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.dataset_validator
```
Checks required fields, timestamp order (`end > start`), language tags, `memory_type` values, verified ratios, and total clean mother-only voice minutes.

---

## Audio Preparation Timeline (10+ Hours)

| Step | Scope | Effort |
| :--- | :--- | :--- |
| Inventory & backup | All `.mp3` + `.txt` | 0.5–1 day |
| FFmpeg normalization & quality scan | All 10+ hrs (automated) | 0.5 day |
| Pilot diarization + dual ASR (Colab/Kaggle) | 30–60 min sample | 0.5–1 day |
| Pilot manual review (Audio Validator) | Compare, map speakers, verify | 2–3 days |
| Full batch ASR + diarization (Colab/Kaggle) | Remaining 9+ hrs | 1–2 days compute |
| Prioritized transcript verification | Key memories + clean voice clips | 5–10 days (part-time) |
| Voice subset filtering | Non-overlapping mother-only clips | 1–2 days |

## Deliverables & Exit Criteria
- `backend/app/ingestion/inventory.py`
- `backend/app/ingestion/audio_processor.py`
- `backend/app/ingestion/text_processor.py`
- `backend/app/ingestion/dataset_validator.py`
- `backend/app/ingestion/transcript_exporter.py`
- `notebooks/01_pilot_diarization_dual_asr_colab.ipynb`
- `notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb`
- `tools/audio_validator/` (local audio playback, speaker naming & transcript verification app)
- Verified 30–60 min gold pilot + draft full dataset + actual usable voice-minutes report.
