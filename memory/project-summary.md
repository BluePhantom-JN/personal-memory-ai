# Mother AI — Project Summary

## Goals
- Private, local-first, single-user multilingual (Tamil / English / Tamil-English mixed) personal memory AI.
- Built from verified 2-speaker `.mp3` call recordings (`mother` / `son`) and WhatsApp `.txt` exports.
- Every factual answer must cite underlying verified memories or explicitly abstain when none match.

## Constraints
- **Local machine (CPU-only):** Windows, Intel Core i7-8650U, 16 GB RAM — runs FastAPI (`:8000`), MongoDB (`:27017`), Qdrant (`:6333`), FFmpeg prep, Audio Validator (`:8010`), and Angular UI (`:4200`).
- **GPU offload (Colab / Kaggle):** `pyannote.audio` diarization (`num_speakers=2`), ASR benchmarking/batch runs, TTS evaluation, and optional QLoRA fine-tuning live in `notebooks/*.ipynb`.
- **Privacy:** Bind services to `127.0.0.1` only. Never commit `.env`, `data/raw/**`, `data/intermediate/**`, `data/curated/**`, `data/evaluation/**`, or model weights (`models/**`).
- **Data integrity:** Keep `data/raw/` strictly read-only. Never overwrite `text_original`. Never index `memory_type: "generated"` replies as factual memories; label AI outputs explicitly.

## Phase Status
Source of truth: [README.md](../README.md) and [docs/README.md](../docs/README.md).
- **Phase 0** (Setup, Docker MongoDB + Qdrant, FastAPI starter): Complete
- **Phase 1** (Inventory, FFmpeg, WhatsApp parser, diarization/ASR notebooks, Audio Validator): Complete
- **Phase 2** (MongoDB + Qdrant Hybrid RAG, `BAAI/bge-m3`): Complete
- **Phase 3** (LLM, `personality.yaml`, prompt builder, response validator): Complete
- **Phase 4** (Voice ASR/TTS, `/voice/synthesize`, `/chat/voice`): Complete
- **Phase 5** (Angular 21 UI): In progress — Conversation and Evaluation screens built; Memory Archive, Recording Library planned
- **Phase 6** (Experiments 1–3, optional QLoRA fine-tuning): Planned

## Interfaces & Contracts
- **FastAPI entrypoint:** [backend/app/main.py](../backend/app/main.py) (prefix `/api/v1`)
  - `GET /api/v1/health` — [health.py](../backend/app/api/v1/health.py)
  - `GET /api/v1/conversations`, `GET /api/v1/conversations/{conversation_id}` — [conversations.py](../backend/app/api/v1/conversations.py)
  - `GET /api/v1/memories/search` — [memories.py](../backend/app/api/v1/memories.py)
  - `POST /api/v1/chat`, `GET /api/v1/chat/{chat_id}/sources` — [chat.py](../backend/app/api/v1/chat.py)
  - `POST /api/v1/voice/synthesize`, `GET /api/v1/voice/audio/{audio_id}`, `POST /api/v1/chat/voice` — [voice.py](../backend/app/api/v1/voice.py)
- **Error status mapping (`main.py`):** `LLMConfigurationError`/`AudioValidationError` → `400`, `UploadTooLargeError` → `413`, `AudioFormatError` → `415`, `LLMUnavailableError`/`VoiceBackendUnavailableError` → `503`.
- **Config template:** [.env.example](../.env.example) (`MONGODB_URI`, `QDRANT_URL`, `QDRANT_COLLECTION`, `DEFAULT_NUM_SPEAKERS=2`, `AUDIO_TARGET_SAMPLE_RATE=16000`, `EMBEDDING_MODEL=BAAI/bge-m3`, `LLM_PROVIDER=auto`, `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `PERSONALITY_CONFIG_PATH`, `CHAT_DEFAULT_TOP_K=5`, `CHAT_MAX_HISTORY_TURNS=6`, `CHAT_MIN_RETRIEVAL_CONFIDENCE=0.25`, `VOICE_CHAT_RESPONDER=placeholder`, `HF_TOKEN`). Voice remote URLs documented in `README.md`: `VOICE_TTS_COLAB_URL`, `VOICE_ASR_COLAB_URL` (inspect `backend/app/core/config.py` for defaults).
- **Frontend proxy:** `frontend/proxy.conf.json` forwards `/api` to FastAPI (`127.0.0.1:8000`).

## Key File Paths
- **Backend modules:** `backend/app/core/`, `backend/app/database/` (`mongodb.py`, `qdrant.py`), `backend/app/ingestion/`, `backend/app/memory/`, `backend/app/intelligence/` (includes `personality.yaml`), `backend/app/voice/`, `backend/app/schemas/`
- **Backend tests:** `backend/tests/` (16 `test_*.py` modules)
- **Frontend (Phase 5):** `frontend/src/app/chat/` (`chat.*`, `source-panel.*`), `frontend/src/app/core/` (`chat-api.ts`, `conversation.ts`, `citations.ts`, `voice-recorder.ts`)
- **Tools:** `tools/audio_validator/app.py`, `tools/audio_validator/static/index.html`
- **Notebooks:** `notebooks/01_pilot_diarization_dual_asr_colab.ipynb`, `notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb`, `notebooks/02_batch_transcription.ipynb`, `notebooks/03_tts_voice_evaluation.ipynb`
- **Infra / CI:** `docker/docker-compose.yml`, `.github/workflows/git.yml`, `.github/workflows/pytest-pr-main.yml`
- **Docs & Skills:** `docs/phase-0-setup.md` through `docs/phase-6-finetuning-eval.md`, `.agents/skills/mother-ai-phase/SKILL.md`, `.agents/skills/session-summary/SKILL.md`

## Ambiguous / Check Directly
- **TTS candidate list:** `README.md` (top / Phase 4 intro) and `docs/README.md` mention `IndicF5` / `Indic-Speak`, while `README.md` Phase 4 step 4 says `XTTS-v2` and `Indic-Speak` are excluded. Inspect [docs/phase-4-voice-synthesis.md](../docs/phase-4-voice-synthesis.md) and [notebooks/03_tts_voice_evaluation.ipynb](../notebooks/03_tts_voice_evaluation.ipynb) before changing TTS code or docs.
- **Exact settings defaults beyond `.env.example`:** Inspect `backend/app/core/config.py`.
- **Uncommitted skill doc:** `.agents/skills/doc-on-change/SKILL.md` exists locally (untracked).
