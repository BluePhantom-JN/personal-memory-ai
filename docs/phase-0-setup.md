# Phase 0 — Environment & Repository Setup

**Timeline:** Days 1–2  
**Status:** Complete (scaffold verified; local installs below ready to run)

---

## Objective
Establish a clean, privacy-safe modular monolith workspace tailored to:
- **Local machine:** Intel Core i7-8650U, 16 GB RAM, CPU-only, ~183 GB free storage
- **GPU offload:** Google Colab
- **Data:** `.mp3` 2-speaker calls + WhatsApp `.txt` exports
- **Users:** Single user (`127.0.0.1`-only bindings)

## Architecture Scope
```text
d:\1\python\mano\
├── backend/app/          # FastAPI core, config, logging, health endpoint
├── frontend/             # Reserved for Angular UI (Phase 5)
├── data/                 # Gitignored personal data (raw/ is read-only)
├── notebooks/            # Google Colab GPU notebooks
├── training/             # Fine-tuning & evaluation scripts (Phase 6)
├── models/               # Local weights (gitignored)
├── docker/               # docker-compose.yml (MongoDB 7 + Qdrant)
└── docs/                 # Phase-by-phase documentation
```

## Working Steps Completed
1. Initialized Git repository on `main`.
2. Created the 31-directory modular structure with `__init__.py` and `.gitkeep` markers.
3. Added `.gitignore` blocking `data/raw/**`, `data/intermediate/**`, `data/curated/**`, `data/evaluation/**`, `data/archive/**`, `.env`, audio files, and model weights.
4. Added `.env.example` with `DEFAULT_NUM_SPEAKERS=2`, `AUDIO_TARGET_SAMPLE_RATE=16000`, and local DB URLs.
5. Created `docker/docker-compose.yml` running MongoDB 7 (`127.0.0.1:27017`) and Qdrant (`127.0.0.1:6333`).
6. Created CPU-friendly `backend/requirements-core.txt` and FastAPI starter with `GET /api/v1/health`.
7. Verified `py_compile` and `docker compose config --quiet` (both exit `0`).

## Local Setup Checklist (Run Once)
```powershell
winget install Gyan.FFmpeg
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements-core.txt
docker compose -f docker/docker-compose.yml up -d mongodb qdrant
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

## Persona Settings
`PERSONAS_CONFIG_PATH` and `DEFAULT_PERSONA_ID` in `.env` select the persona registry and the default persona. See [personas.md](personas.md).

## Exit Criteria
- `http://127.0.0.1:8000/api/v1/health` returns `"status": "ok"` for both `mongodb` and `qdrant`.
- `ffmpeg -version` succeeds in PowerShell.
- Copies of raw `.mp3` files are in `data/raw/audio/calls/` and WhatsApp `.txt` files in `data/raw/text/whatsapp/`.
