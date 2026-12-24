# Mother AI

Private, local-first, multilingual (Tamil / English / Tamil-English mixed) personal memory AI built from verified 2-speaker `.mp3` call recordings and WhatsApp `.txt` exports.

## Environment Profile
- **Local Machine:** Intel Core i7-8650U, 16 GB RAM, CPU-only (~183 GB free) — runs FastAPI, MongoDB, Qdrant, FFmpeg normalization, and Angular UI.
- **Google Colab (GPU):** Runs heavy ML workloads — `pyannote.audio` diarization (`num_speakers=2`), dual ASR benchmarking (`faster-whisper` vs. AI4Bharat Indic ASR), optional `LoRA / QLoRA` fine-tuning, and Tamil TTS evaluation.
- **Users:** Single-user private app (`127.0.0.1`-only database bindings).

## Phase Status

| Phase | Scope | Doc | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Repo scaffold, Docker (MongoDB + Qdrant), FastAPI starter | [phase-0-setup.md](docs/phase-0-setup.md) | Complete |
| **Phase 1** | Inventory, FFmpeg normalization, WhatsApp parser, Colab dual-ASR notebook | [phase-1-dataset-audio.md](docs/phase-1-dataset-audio.md) | Complete |
| **Phase 2** | MongoDB + Qdrant Hybrid RAG memory engine (`BGE-M3`) | [phase-2-memory-rag.md](docs/phase-2-memory-rag.md) | Complete |
| **Phase 3** | LLM, `personality.yaml`, prompt builder, response validator | [phase-3-llm-personality.md](docs/phase-3-llm-personality.md) | Next |
| **Phase 4** | Voice ASR/TTS (`IndicF5` / `Indic-Speak`) & `/chat/voice` | [phase-4-voice.md](docs/phase-4-voice.md) | Planned |
| **Phase 5** | Angular UI (Conversation, Memory Archive, Recording Library, Eval) | [phase-5-angular-ui.md](docs/phase-5-angular-ui.md) | Planned |
| **Phase 6** | Controlled Experiments 1–3 & optional Colab QLoRA fine-tuning | [phase-6-finetuning-eval.md](docs/phase-6-finetuning-eval.md) | Planned |

Full architecture diagrams and working flows live in [docs/README.md](docs/README.md).

## Directory Layout
```text
mother-ai/
├── .agents/skills/    # Project skill (mother-ai-phase)
├── backend/           # FastAPI modular monolith (CPU-friendly core)
├── frontend/          # Angular application (Phase 5)
├── data/              # Personal data — gitignored (keep raw/ read-only)
│   ├── raw/           # Place .mp3 calls and WhatsApp .txt exports here
│   ├── intermediate/  # Normalized 16kHz WAV, pilot audio, reports, transcripts
│   ├── curated/       # Verified JSONL datasets
│   └── evaluation/
├── docs/              # Architecture & phase-by-phase plans
├── notebooks/         # Google Colab GPU notebooks
├── training/          # Dataset prep, LoRA experiments, eval scripts
├── models/            # Local model weights (gitignored)
└── docker/            # Local MongoDB + Qdrant Compose setup
```

---

## Phase 0 — Setup & Start Local Services

1. **Ensure FFmpeg is installed** (`ffmpeg -version`). If missing:
   ```powershell
   winget install Gyan.FFmpeg
   ```
2. **Copy environment template**:
   ```powershell
   Copy-Item .env.example .env
   ```
3. **Create Python virtual environment & install core dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements-core.txt
   ```
4. **Start MongoDB and Qdrant** (Docker Desktop must be running):
   ```powershell
   docker compose -f docker/docker-compose.yml up -d
   ```
5. **Run FastAPI backend**:
   ```powershell
   uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
   ```
6. **Verify**: Open `http://127.0.0.1:8000/api/v1/health` (expect `"status": "ok"` for both `mongodb` and `qdrant`).

---

## Phase 1 — Operate Dataset & Audio Pipeline

Full walkthrough: [docs/phase-1-dataset-audio.md](docs/phase-1-dataset-audio.md)

### 1. Add Raw Data (Read-Only Copies)
- Copy `.mp3` call recordings into `data/raw/audio/calls/`.
- Copy WhatsApp `.txt` exports into `data/raw/text/whatsapp/`.

### 2. Run Local Ingestion Scripts
```powershell
$env:PYTHONPATH="backend"

# 1. Read-only inventory (SHA-256 hash, duplicates, duration, codec)
python -m app.ingestion.inventory

# 2. Normalize audio to 16 kHz mono 16-bit PCM WAV + stage 45-min pilot for Colab
python -m app.ingestion.audio_processor --pilot-minutes 45

# 3. Parse WhatsApp .txt exports (replace names with exact WhatsApp sender names)
python -m app.ingestion.text_processor --mother-name "Amma" --son-name "Aravind"

# 4. Validate curated JSONL files and check clean mother-only voice minutes
python -m app.ingestion.dataset_validator
```

**Expected outputs:**
- `data/intermediate/inventory.json` & `inventory_summary.json`
- `data/intermediate/normalized_audio/` (16 kHz mono WAVs)
- `data/intermediate/audio_quality.json` & `normalization_report.json`
- `data/intermediate/pilot_audio/` + `pilot_manifest.json`
- `data/curated/whatsapp_conversations.jsonl` & `whatsapp_segments.jsonl`

### 3. Run 2-Speaker Diarization & Dual ASR (Colab OR Kaggle GPU)
Both dedicated notebooks run `pyannote/speaker-diarization-3.1` (`num_speakers=2`) + **`faster-whisper`** + **AI4Bharat `IndicConformer` (NeMo)** in one notebook using isolated `uv` environments:

- **Google Colab:** [notebooks/01_pilot_diarization_dual_asr_colab.ipynb](notebooks/01_pilot_diarization_dual_asr_colab.ipynb)
  - Upload `data/intermediate/pilot_audio/` to `MyDrive/mother_ai/pilot_audio/`.
  - Add `HF_TOKEN` in Colab Secrets and select a GPU runtime (`T4`/`L4`/`A100`).
  - Download `pilot_asr_comparison.jsonl` from `MyDrive/mother_ai/pilot_outputs/`.
- **Kaggle:** [notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb](notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb)
  - Upload `data/intermediate/pilot_audio/` as a **Private** Kaggle Dataset and attach via **Add Input**.
  - Set Accelerator to `GPU T4 x2`, Internet to **On**, and attach `HF_TOKEN` via **Add-ons → Secrets**.
  - Download `pilot_asr_comparison.jsonl` from `/kaggle/working/pilot_outputs/`.

- **Full-batch audio (Colab or Kaggle):** [notebooks/02_batch_transcription.ipynb](notebooks/02_batch_transcription.ipynb)
  - Upload `data/intermediate/normalized_audio/*.wav` to `MyDrive/mother_ai/normalized_audio/` (Colab) or a **Private** Kaggle Dataset.
  - Set `ASR_MODEL` to the winning pilot model (`'whisper'`, `'indic'`, or `'both'`). Runs resumable 2-speaker diarization + overlap flagging (`overlapping: true/false`) and saves `batch_transcripts.jsonl` + `batch_progress.json`.
  - Download `batch_transcripts.jsonl` to `data/intermediate/transcripts/` for verification in the Audio Validator.

### 4. Validate Audio, Name Speakers & Verify Transcripts (Local Web App)
Place the downloaded `pilot_asr_comparison.jsonl` in `data/intermediate/pilot_outputs/`, then launch the local [Audio Validator](tools/audio_validator/README.md):
```powershell
python tools/audio_validator/app.py
```
Open `http://127.0.0.1:8010` to play exact segment clips, create/assign custom speaker names, map `SPEAKER_00` / `SPEAKER_01` per recording, compare `whisper_text` vs. `indic_text`, and save `pilot_asr_verified.jsonl`.

### 5. Run Phase 1 Tests
```powershell
$env:PYTHONPATH="backend"
pytest backend/tests/test_ingestion.py backend/tests/test_audio_validator.py -v
```

---

## Phase 2 — Hybrid RAG Memory Engine

Full architecture & specification: [docs/phase-2-memory-rag.md](docs/phase-2-memory-rag.md)

### 1. Start MongoDB & Qdrant (Local Only)
Ensure Docker Desktop is running, then start local `127.0.0.1` services:
```powershell
docker compose -f docker/docker-compose.yml up -d
```

### 2. Load Curated JSONL Datasets into MongoDB + Qdrant
Reads any present files under `data/curated/` (`conversations.jsonl`, `whatsapp_conversations.jsonl`, `speaker_segments.jsonl`, `whatsapp_segments.jsonl`, `memories.jsonl`, `personality_observations.jsonl`), skips missing optional files cleanly, creates 3–8 turn overlapping chunks, excludes `generated` records from factual Qdrant indexing, and prints JSON counts only:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.memory.loader --curated-dir data/curated
```
Optional flags:
- `--in-memory`: run with in-memory stores for dry-run validation
- `--embedding-backend bge_m3|local_fallback|auto`: select `BAAI/bge-m3` or CPU fallback
- `--recreate-collection`: drop and rebuild the Qdrant hybrid collection

### 3. Start FastAPI & Query Phase 2 Endpoints
Start the backend bound to `127.0.0.1:8000`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Query conversations and hybrid memory search from PowerShell:
```powershell
# List stored conversations (supports limit, offset, source_type, language, speaker, verified)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/conversations?limit=20&offset=0"

# Fetch a single conversation with ordered turns
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/conversations/<conversation_id>"

# Hybrid RRF search across Tamil / English / mixed memories with citations & turns
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/memories/search?q=clinic+checkup&mode=hybrid&top_k=5"
```
**Verification check:**
- `GET /api/v1/conversations` returns `{ items, total, limit, offset }`.
- `GET /api/v1/memories/search` returns `{ query, normalized_query, detected_language, mode, total, results }` where every result includes `citation` (`conversation_id`, `segment_id`, timestamps) and hydrated MongoDB `turns`. Passing `memory_type=generated` returns HTTP `400`; whitespace-only `q` returns HTTP `422`; offline DBs return HTTP `503`.

### 4. Run Retrieval Evaluation Benchmark
Generate the 60-question synthetic multilingual benchmark (`ta`, `en`, `ta-en`, `unanswerable`) and measure `Recall@5`, `MRR`, and abstention rate across `hybrid`, `dense`, and `keyword` modes:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.memory.evaluate --synthetic --generate-dataset data/evaluation/retrieval_test.jsonl --report-out data/evaluation/retrieval_baseline_report.json
```
To evaluate against your own local curated dataset in-memory or against live services:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.memory.evaluate --dataset data/evaluation/retrieval_test.jsonl --curated-dir data/curated --in-memory --report-out data/evaluation/curated_eval_report.json
```
**Expected outputs (gitignored):**
- `data/evaluation/retrieval_test.jsonl` (60 questions)
- `data/evaluation/retrieval_baseline_report.json` (confirming `hybrid` achieves higher `Recall@5` and `MRR` than both `dense` and `keyword`)

### 5. Run Phase 2 Tests
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## Privacy Rules
- Never commit anything under `data/raw/`, `data/intermediate/`, `data/curated/`, `data/evaluation/`, or `.env`.
- Keep original `.mp3` files and WhatsApp `.txt` exports read-only.
- Keep your Google Drive pilot folder private and do not share Colab notebook outputs publicly.
