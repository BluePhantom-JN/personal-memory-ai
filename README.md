# Mother AI

Private, local-first, multilingual (Tamil / English / Tamil-English mixed) personal memory AI built from verified audio recordings (`.mp3`) and WhatsApp text exports (`.txt`).

## Environment Profile
- **Local Machine:** Intel Core i7-8650U, 16 GB RAM, CPU-only (~183 GB free) — runs FastAPI, MongoDB, Qdrant, FFmpeg normalization, and Angular UI.
- **Google Colab (GPU):** Runs heavy ML workloads — `pyannote.audio` diarization (`num_speakers=2`), dual ASR benchmarking (`faster-whisper` vs. AI4Bharat Indic ASR), optional `LoRA / QLoRA` fine-tuning, and Tamil TTS evaluation.
- **Users:** Single-user private app (`127.0.0.1`-only database bindings).

## Directory Layout
```text
mother-ai/
├── backend/       # FastAPI modular monolith (CPU-friendly core)
├── frontend/      # Angular application (Phase 5)
├── data/          # Personal data — gitignored (keep raw/ read-only)
│   ├── raw/       # Place .mp3 calls and WhatsApp .txt exports here
│   ├── intermediate/  # Normalized 16kHz WAV, VAD, diarization, transcripts
│   ├── curated/   # Verified JSONL datasets
│   └── evaluation/
├── notebooks/     # Google Colab GPU notebooks
├── training/      # Dataset prep, LoRA experiments, eval scripts
├── models/        # Local model weights (gitignored)
└── docker/        # Local MongoDB + Qdrant Compose setup
```

## Quick Start (Phase 0)

1. **Install FFmpeg** (required for audio normalization):
   ```powershell
   winget install Gyan.FFmpeg
   ```
2. **Copy environment template**:
   ```powershell
   Copy-Item .env.example .env
   ```
3. **Start MongoDB and Qdrant** (Docker Desktop must be running):
   ```powershell
   docker compose -f docker/docker-compose.yml up -d
   ```
4. **Create Python virtual environment & install core dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements-core.txt
   ```
5. **Run FastAPI backend**:
   ```powershell
   uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
   ```
6. **Health check**: Open `http://127.0.0.1:8000/api/v1/health`.

## Privacy Rules
- Never commit anything under `data/raw/`, `data/intermediate/`, `data/curated/`, or `.env`.
- Keep original `.mp3` files and WhatsApp `.txt` exports read-only.
- When moving pilot audio to Google Colab, use a private Google Drive folder and do not share notebook outputs publicly.
