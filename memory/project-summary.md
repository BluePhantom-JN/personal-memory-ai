# Mother AI: Project Summary

Stable facts: goal, environment, options, plan. Current state and next step: [handoff.md](handoff.md). Permanent choices: [decisions.md](decisions.md).

## Goal
Private, single-user, local-first AI that talks in the style and voice of two family **personas**, `mother` (default) and `sister`. It works in Tamil, English and mixed, from their call recordings and WhatsApp chats. Facts about the past must come from stored memories. Everything generated is marked AI-generated in the API and saved data, not on each reply in the UI.

## How it works
Calls (MP3) → 16 kHz WAV → Kaggle GPU (speaker split + Tamil ASR) → Audio Validator → `data/curated/<persona>/` → MongoDB + Qdrant → `/chat` (hybrid search + LLM) → optional cloned voice → Angular UI.

Each persona has its own database, Qdrant collection, personality file and voice clips ([docs/personas.md](../docs/personas.md)).

## Phases
| Phase | Status | Doc |
| :--- | :--- | :--- |
| 0 Setup | Done | [phase-0](../docs/phase-0-setup.md) |
| 1 Audio, transcripts, validator | Done | [phase-1](../docs/phase-1-dataset-audio.md) |
| 2 Memory search | Done, needs tuning | [phase-2](../docs/phase-2-memory-rag.md) |
| 3 LLM chat, companion mode | Done | [phase-3](../docs/phase-3-llm-personality.md) |
| 4 Voice | Code done; the GPU server is started by hand | [phase-4](../docs/phase-4-voice-synthesis.md) |
| 5 Angular UI | Conversation and Evaluation done; 2 screens missing | [phase-5](../docs/phase-5-angular-ui.md) |
| 6 Fine-tuning | Not started, optional | [phase-6](../docs/phase-6-finetuning-eval.md) |

## Environment
- Windows 11, i7-8650U, 16 GB RAM, no NVIDIA GPU. Heavy models run on Kaggle or Colab (`notebooks/`).
- Python 3.10 in `.venv`, Node 24, Angular 21, Docker Desktop. Run commands from the repo root in PowerShell.
- All services bind to `127.0.0.1`: API 8000, UI 4200, MongoDB 27017, Qdrant 6333, Audio Validator 8010, optional local IndicF5 8020.

```powershell
docker compose -f docker/docker-compose.yml up -d            # whole app; add --build after code changes

# Or by hand, for live reload (stop the backend and frontend containers first)
$env:PYTHONPATH="backend"
docker compose -f docker/docker-compose.yml up -d mongodb qdrant
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
cd frontend; npm start                          # UI, in a second window
.\.venv\Scripts\python.exe -m pytest backend/tests -q
cd frontend; npm test -- --watch=false
```

Main `.env` settings (template: [.env.example](../.env.example); all defaults: [config.py](../backend/app/core/config.py)):

| Setting | In use | Note |
| :--- | :--- | :--- |
| `EMBEDDING_BACKEND`, `EMBEDDING_MODEL` | `bge_m3`, local copy in `models/` | Load and search with the same backend, or scores are 0 |
| `LLM_PROVIDER`, `LLM_MODEL` | `openai_compatible`, `gemini-3.5-flash-lite` | Hosted: chat text and matching transcript parts leave the computer |
| `VOICE_CHAT_RESPONDER` | `phase3` | The default `placeholder` ignores memories |
| `VOICE_TTS_COLAB_URL` | set | Fixed with an ngrok domain (`NGROK_DOMAIN` in notebook 03); a `cloudflared` address changes every run |
| `RETRIEVAL_RELEVANT_DENSE_SCORE`, `RETRIEVAL_RELEVANT_SPARSE_SCORE` | 0.54, 0.27 | Decide if a search found real evidence; tuned for `bge_m3` on mother, checked on sister |

## Options
| Choice | Options | Recommendation |
| :--- | :--- | :--- |
| LLM | Hosted Gemini / local Ollama (`gemma4:e2b-it-qat` is installed) | Gemini for now; compare the local model on the same questions if privacy matters more |
| Voice (TTS) | Kaggle/Colab GPU / local CPU server in `tools/indicf5_local` (15-30+ s per sentence) | Kaggle GPU. XTTS-v2 has no Tamil and is excluded |
| Speech input (ASR) | `faster-whisper` on this computer / remote `VOICE_ASR_COLAB_URL` | Install `faster-whisper` first and check its speed |
| Reply style | `companion` / `recall`, set per persona in `backend/app/intelligence/personas/` | Companion for chat; recall for evaluation |
| LLM fine-tuning | Memory search only / add QLoRA | Skip unless it beats memory search in the Phase 6 gate |
| Voice fine-tuning (later) | Plain IndicF5 cloning / fine-tune IndicF5 with `f5_tts/train/finetune_cli.py` from [AI4Bharat/IndicF5](https://github.com/AI4Bharat/IndicF5) | Later, only if plain cloning is not close enough; see below |

**Voice fine-tuning, for later (not started):**
- It needs a GPU (Kaggle), so the training clips and text would be uploaded as a private dataset. Get each person's permission first.
- Start with `sister` (443 min of clips; `mother` has 40). Pick 45-60 min of the cleanest clips and correct their text by ear.
- Risks: mostly unchecked transcripts, 16 kHz phone-quality audio (the model outputs 24 kHz), and no fine-tuning guide for IndicF5, so the scripts may need changes.
- Keep the trained model only if it clearly beats plain cloning on the same 5-10 Tamil sentences.

## Where the code is
- `backend/app/`: `api/v1/` (endpoints), `ingestion/`, `memory/`, `intelligence/`, `voice/`, `database/`, `core/` (settings, personas)
- `frontend/src/app/`: `chat/`, `evaluation/`, `core/`
- `tools/audio_validator/`, `tools/indicf5_local/`, `notebooks/`, `backend/tests/`

## Rules
- `data/raw/` is read-only. Never overwrite `text_original`. Never index generated replies as memories.
- Never commit `data/`, `models/`, `.env`, real names, phone numbers, transcripts or tunnel addresses. `memory/` is tracked in Git.
- After a code change, update its doc ([doc-on-change](../.agents/skills/doc-on-change/SKILL.md)).
