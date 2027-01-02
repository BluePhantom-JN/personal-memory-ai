# Mother AI

Private, local-first, multilingual (Tamil / English / Tamil-English mixed) personal memory AI built from verified 2-speaker `.mp3` call recordings and WhatsApp `.txt` exports.

## Environment Profile
- **Local Machine:** Intel Core i7-8650U, 16 GB RAM, CPU-only (~183 GB free) — runs FastAPI, MongoDB, Qdrant, FFmpeg normalization, and Angular UI.
- **Google Colab (GPU) and Kaggle (GPU T4 x 2):** Runs heavy ML workloads — `pyannote.audio` diarization (`num_speakers=2`), dual ASR benchmarking (`faster-whisper` vs. AI4Bharat Indic ASR), optional `LoRA / QLoRA` fine-tuning, and Tamil TTS evaluation.
- **Users:** Single-user private app (`127.0.0.1`-only database bindings).

## Phase Status

| Phase | Scope | Doc | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Repo scaffold, Docker (MongoDB + Qdrant), FastAPI starter | [phase-0-setup.md](docs/phase-0-setup.md) | Complete |
| **Phase 1** | Inventory, FFmpeg normalization, WhatsApp parser, Colab dual-ASR notebook | [phase-1-dataset-audio.md](docs/phase-1-dataset-audio.md) | Complete |
| **Phase 2** | MongoDB + Qdrant Hybrid RAG memory engine (`BGE-M3`) | [phase-2-memory-rag.md](docs/phase-2-memory-rag.md) | Complete |
| **Phase 3** | LLM, `personality.yaml`, prompt builder, response validator | [phase-3-llm-personality.md](docs/phase-3-llm-personality.md) | Complete |
| **Phase 4** | Voice ASR/TTS (`IndicF5` / `Indic-Speak`) & `/chat/voice` | [phase-4-voice.md](docs/phase-4-voice.md) | Complete |
| **Phase 5** | Angular UI (Conversation, Memory Archive, Recording Library, Eval) | [phase-5-angular-ui.md](docs/phase-5-angular-ui.md) | In progress (Conversation and Evaluation screens done) |
| **Personas** | Separate memories, personality, and voice for Mom and Sister | [personas.md](docs/personas.md) | Code complete; Sister calls not yet transcribed |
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
└── docker/            # Compose setup: MongoDB, Qdrant, backend, UI
```

---

## Start the App (One Command)

With Docker Desktop running and `.env` created (Phase 0, step 2), start MongoDB, Qdrant, the backend, and the UI:
```powershell
docker compose -f docker/docker-compose.yml up -d
```
Open `http://127.0.0.1:4200`. The first run builds the images, which takes a while. Later runs reuse them.

| When | Run |
| :--- | :--- |
| You edited `.env` | the same `up -d` command (it recreates the backend) |
| You changed code | `docker compose -f docker/docker-compose.yml up -d --build` |
| Something looks wrong | `docker compose -f docker/docker-compose.yml logs -f backend` |
| You are done | `docker compose -f docker/docker-compose.yml stop` |

- **Do not use `down -v`:** it deletes the database volumes.
- **Cloned voice:** start [notebook 03](notebooks/03_tts_voice_evaluation.ipynb) on Kaggle separately. With an ngrok domain its URL stays the same, so `VOICE_TTS_COLAB_URL` is set once ([setup](docs/phase-4-step-by-step.md#4-how-to-connect-gpu-google-colab-or-kaggle)). Text chat works without it.
- **Servers on this computer** (Ollama, local IndicF5): inside the container `127.0.0.1` is the container itself, so use `http://host.docker.internal:<port>` in `.env`.
- **Temporary public link:** put `SHARE_USER` and a long random `SHARE_PASSWORD` in `docker/.env.share` (gitignored), then run `docker compose -f docker/docker-compose.yml --profile share up -d`. `docker logs mother-ai-tunnel` shows the `trycloudflare.com` address, which changes when the tunnel restarts. Anyone with the password can read every persona's conversations. Close it with `docker compose -f docker/docker-compose.yml stop tunnel share`.
- **Developing with live reload:** start only the databases with `docker compose -f docker/docker-compose.yml up -d mongodb qdrant`, then run the backend and UI by hand as described below. Stop the `backend` and `frontend` containers first, because they use the same ports.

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
   docker compose -f docker/docker-compose.yml up -d mongodb qdrant
   ```
5. **Run FastAPI backend**:
   ```powershell
   uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
   ```
6. **Verify**: Open `http://127.0.0.1:8000/api/v1/health` (expect `"status": "ok"` for both `mongodb` and `qdrant`).

---

## Personas — Mom and Sister

The app holds two separate sets of memories, `mother` (default) and `sister`. Each has its own database, collection, personality, chat history, and voice clips. Pick one with the switcher at the top of the UI, `persona_id` in the API, or `--persona` in the tools. **All commands for both: [docs/personas.md](docs/personas.md).** The phase sections below show the `mother` commands.

Quick check with the backend running:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/personas | Select-Object persona_id, display_name, has_reference_voice
```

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
python -m app.ingestion.text_processor --out-dir data/curated/mother --mother-name "<exact sender name>" --son-name "<your exact sender name>"

# 4. Validate curated JSONL files and check clean mother-only voice minutes
python -m app.ingestion.dataset_validator
```

**Expected outputs:**
- `data/intermediate/inventory.json` & `inventory_summary.json`
- `data/intermediate/normalized_audio/` (16 kHz mono WAVs)
- `data/intermediate/audio_quality.json` & `normalization_report.json`
- `data/intermediate/pilot_audio/` + `pilot_manifest.json`
- `data/curated/mother/whatsapp_conversations.jsonl` & `whatsapp_segments.jsonl`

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

- **Full-batch audio (Kaggle GPU + IndicConformer):** [notebooks/02_batch_transcription.ipynb](notebooks/02_batch_transcription.ipynb)
  - Stage the calls with `app.ingestion.subset_selector`, attach them as a **Private** Kaggle Dataset, and set `PERSONA_ID` in the first code cell (or set `GDRIVE_FILE_ID` in the optional Drive download cell).
  - Runs resumable 2-speaker diarization (`pyannote.audio`) + overlap flagging (`overlapping: true/false`) + AI4Bharat `IndicConformer` Tamil ASR with live `tqdm` progress bars, saving `batch_transcripts.jsonl` and `batch_progress.json` under `/kaggle/working/transcripts_<persona>/`.
  - Uses every visible GPU, so choose `GPU T4 x2`. Settings: `NUM_GPUS`, `INDIC_BATCH_SIZE`.
  - Optional: add a `skip_files.txt` to the dataset so pilot calls are not transcribed again ([how](docs/phase-1-dataset-audio.md)).
  - Download `batch_transcripts.jsonl` to `data/intermediate/transcripts/<persona>/` for verification in the Audio Validator.

### 4. Validate Audio, Name Speakers & Verify Transcripts (Local Web App)
Place the downloaded `pilot_asr_comparison.jsonl` in `data/intermediate/pilot_outputs/`, then launch the local [Audio Validator](tools/audio_validator/README.md):
```powershell
python tools/audio_validator/app.py --persona mother
```
Open `http://127.0.0.1:8010` to confirm the speakers in each recording, then listen to each clip and correct its text. Reviews save to `pilot_asr_verified.jsonl`.

Export the verified turns as Phase 2 input (`data/curated/mother/speaker_segments.jsonl` and `conversations.jsonl`):
```powershell
$env:PYTHONPATH="backend"
python -m app.ingestion.transcript_exporter --input data/intermediate/transcripts/mother/batch_transcripts_verified.jsonl --out-dir data/curated/mother --overwrite
```

### 5. Run Phase 1 Tests
```powershell
$env:PYTHONPATH="backend"
pytest backend/tests/test_ingestion.py backend/tests/test_audio_validator.py backend/tests/test_transcript_exporter.py -v
```

---

## Phase 2 — Hybrid RAG Memory Engine

Full architecture & specification: [docs/phase-2-memory-rag.md](docs/phase-2-memory-rag.md)

### 1. Start MongoDB & Qdrant (Local Only)
Ensure Docker Desktop is running, then start local `127.0.0.1` services:
```powershell
docker compose -f docker/docker-compose.yml up -d mongodb qdrant
```

### 2. Load Curated JSONL Datasets into MongoDB + Qdrant
Reads any present files under the persona's `data/curated/<persona>/` (`conversations.jsonl`, `whatsapp_conversations.jsonl`, `speaker_segments.jsonl`, `whatsapp_segments.jsonl`, `memories.jsonl`, `personality_observations.jsonl`), skips missing optional files cleanly, creates 3–8 turn overlapping chunks, excludes `generated` records from factual Qdrant indexing, and prints JSON counts only:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.memory.loader --persona mother --embedding-backend bge_m3 --recreate-collection
```
Optional flags:
- `--persona sister`: load the other persona into its own database and collection
- `--in-memory`: run with in-memory stores for dry-run validation
- `--embedding-backend bge_m3|local_fallback|auto`: select `BAAI/bge-m3` or CPU fallback (**always use the same backend for loading and querying/evaluating**; mixing `bge_m3` and `local_fallback` produces incompatible dense/sparse vectors and `0.0` scores)
- `--recreate-collection`: drop and rebuild the Qdrant hybrid collection (required when switching embedding backends)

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
.\.venv\Scripts\python.exe -m app.memory.evaluate --dataset data/evaluation/retrieval_test.jsonl --curated-dir data/curated/mother --in-memory --report-out data/evaluation/curated_eval_report.json
```
To rebuild and evaluate against your live local services with `bge_m3` (using the same backend for both indexing and evaluation):
```powershell
docker compose -f docker/docker-compose.yml up -d mongodb qdrant
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.memory.loader --persona mother --embedding-backend bge_m3 --recreate-collection
.\.venv\Scripts\python.exe -m app.memory.evaluate --dataset data/evaluation/mother_retrieval_test.jsonl --embedding-backend bge_m3 --report-out data/evaluation/mother_retrieval_report.json
```
*(If `bge_m3` returns `0.0` unanswerable abstention with the defaults, set `RETRIEVAL_RELEVANT_DENSE_SCORE` and `RETRIEVAL_RELEVANT_SPARSE_SCORE` in `.env` for your dataset.)*

**Expected outputs (gitignored):**
- `data/evaluation/retrieval_test.jsonl` (60 questions)
- `data/evaluation/retrieval_baseline_report.json` (confirming `hybrid` achieves higher `Recall@5` and `MRR` than both `dense` and `keyword`)
- `data/evaluation/mother_retrieval_report.json` (live `bge_m3` evaluation against `mother_retrieval_test.jsonl`)

### 5. Run Phase 2 Tests
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## Phase 3 — How to Run / Operate (LLM & Personality Engine)

Full architecture, API contracts, and env vars: [docs/phase-3-llm-personality.md](docs/phase-3-llm-personality.md)

### 1. Configure LLM Provider (Optional)
Default `LLM_PROVIDER=auto` uses `OpenAICompatibleLLMClient` when `LLM_BASE_URL` is set, or the deterministic CPU-only `local_fallback` (`extractive-grounded-v1`) otherwise. Explicit remote providers (`openai_compatible`, `ollama`, `colab_http`) never silently fall back and return HTTP `503` if unconfigured or unreachable. Temporary `429`/`502`/`503`/`504` errors are retried first (`LLM_MAX_RETRIES`, default `2`):
```powershell
# Example: route to local Ollama or Colab/hosted OpenAI-compatible endpoint (Qwen / Llama / Gemma)
$env:LLM_PROVIDER="openai_compatible"
$env:LLM_BASE_URL="http://127.0.0.1:11434/v1"
$env:LLM_MODEL="qwen2.5:7b"
# Optional: route POST /api/v1/chat/voice through Phase 3 instead of the standalone placeholder
$env:VOICE_CHAT_RESPONDER="phase3"
```

### 2. Start Services & Query Phase 3 Chat Endpoints
Ensure MongoDB and Qdrant are running (`docker compose -f docker/docker-compose.yml up -d mongodb qdrant`), then start FastAPI on `127.0.0.1:8000`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
Send a multilingual chat message and inspect its original memory sources:
```powershell
$chat = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/chat" `
  -ContentType "application/json" `
  -Body '{"message":"When is the clinic checkup appointment?","language":"auto"}'
$chat | Select-Object chat_id, session_id, detected_language, grounded, abstained, provider, memory_type, ai_generated_label

# Inspect exact original memory sources stored for this reply
Invoke-RestMethod -Uri ("http://127.0.0.1:8000/api/v1/chat/" + $chat.chat_id + "/sources")
```
**Verification check:**
- `POST /api/v1/chat` returns HTTP `200` with `memory_type: "generated"`, `ai_generated: true`, `ai_generated_label: "AI-generated"`, and `sources[]` linking to exact `conversation_id`, `segment_id`, timestamps, and verbatim `snippet` (or honest abstention with `abstained: true` and `sources: []` when no memory matches).
- `GET /api/v1/chat/{chat_id}/sources` returns the persisted source bundle (`404` if unknown, `400` on invalid `chat_id`, `503` if MongoDB is offline).
- Direct identity questions return transparent AI disclosure (`validation_flags: ["identity_disclosure"]`, `abstained: false`).
- If the LLM itself reports finding nothing, the reply has `abstained: true`, `sources: []`, and `validation_flags: ["llm_abstained"]`.

### 3. Run Experiment 1 (No RAG) vs. Experiment 2 (With RAG) Evaluation
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.intelligence.evaluate `
  --synthetic `
  --generate-dataset data/evaluation/response_test.jsonl `
  --exp1-out data/evaluation/experiment_1_no_rag.jsonl `
  --exp2-out data/evaluation/experiment_2_with_rag.jsonl `
  --report-out data/evaluation/chat_eval_report.json `
  --embedding-backend local_fallback `
  --provider local_fallback
```
To evaluate against local curated data in-memory, pass `--dataset data/evaluation/response_test.jsonl --curated-dir data/curated/mother --in-memory`.  
**Expected outputs (gitignored):** `data/evaluation/response_test.jsonl`, `experiment_1_no_rag.jsonl`, `experiment_2_with_rag.jsonl`, and `chat_eval_report.json` (all tagged `ai_generated: true`).

### 4. Run Phase 3 Tests
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests/test_intelligence_engine.py backend/tests/test_chat_api.py backend/tests/test_chat_evaluation.py backend/tests/test_intelligence_regressions.py -v
```

---

## Phase 4 — How to Run / Operate (Voice ASR/TTS & `/chat/voice`)

Full architecture & specification: [docs/phase-4-voice.md](docs/phase-4-voice.md)

Phase 4 runs immediately on local CPU (no MongoDB, Qdrant, GPU server, or Phase 3 RAG/LLM required — `/api/v1/chat/voice` defaults to `VOICE_CHAT_RESPONDER=placeholder` using `PlaceholderPhase3Responder`, or set `VOICE_CHAT_RESPONDER=phase3` to route through Phase 3 RAG + LLM), or connects to Google Colab / Kaggle GPU via `VOICE_TTS_COLAB_URL` / `VOICE_ASR_COLAB_URL`. **XTTS-v2 is excluded** (no Tamil support); Colab/Kaggle evaluation targets **IndicF5** and **Indic-Speak**.

**Required inputs & safeguards:**
- Optional reference audio clip (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.opus`, `.flac`, or `.webm` — opened strictly read-only; never place outputs under `data/raw/`).
- If no curated clip is available yet, local synthesis still works immediately with default acoustic fallback, and `--synthetic` evaluation generates synthetic fixtures in memory.
- **Mandatory AI-generated labelling:** Every synthesized WAV sidecar JSON, API JSON payload (`ai_generated: true`, `ai_generated_label: "AI-generated"`, `memory_type: "generated"`), WAV HTTP header (`X-Mother-AI-Generated: true`, `X-Mother-AI-Label: AI-generated`, `X-Mother-AI-Memory-Type: generated`), and evaluation report is explicitly tagged **AI-generated**.

### 1. Immediate Voice Synthesis via CLI (Reference Clip + Text -> Playable WAV)
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.voice.tts `
  --text "காலை வணக்கம், நல்லா தூங்கினீங்களா? Today evening call பண்ணு." `
  --ref "<path-to-reference-clip.wav>" `
  --language auto `
  --out data/intermediate/voice_outputs/immediate_playback.wav
```
- Omit `--ref` to synthesize with the default acoustic voice profile without a clip, or pass `--colab-url <tunnel-url>/synthesize --backend indicf5` to use the Colab/Kaggle GPU server.
- **Expected outputs:** `data/intermediate/voice_outputs/immediate_playback.wav` (16 kHz mono 16-bit PCM WAV) and `data/intermediate/voice_outputs/immediate_playback.json` (metadata tagged `ai_generated: true`).

### 2. Start Local FastAPI (`127.0.0.1:8000`) & Call Voice Endpoints
Optional: to route synthesis to your Colab/Kaggle GPU notebook server before starting FastAPI, set:
```powershell
$env:VOICE_TTS_COLAB_URL="https://<your-tunnel-url>/synthesize"
```
Start FastAPI bound to `127.0.0.1:8000`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
Verify all three Phase 4 endpoints from another PowerShell terminal:
```powershell
# 1) Synthesize speech from text (+ optional reference_audio_path) -> JSON with audio_base64 & URL
$synth = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/voice/synthesize" `
  -ContentType "application/json" `
  -Body '{"text":"Good morning, please have your breakfast.","language":"en","response_format":"json"}'
$synth | Select-Object audio_id, synthesized_audio_url, ai_generated, ai_generated_label, memory_type, backend

# 2) Download/play the generated WAV directly (includes X-Mother-AI-Generated headers)
Invoke-WebRequest -Uri ("http://127.0.0.1:8000" + $synth.synthesized_audio_url) `
  -OutFile "data/intermediate/voice_outputs/api_playback.wav"

# 3) End-to-end voice chat: upload audio -> ASR -> PlaceholderPhase3Responder -> TTS
curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/chat/voice" `
  -F "audio=@data/intermediate/voice_outputs/api_playback.wav" `
  -F "language=auto"
```
**Quick verification check:**
- `POST /api/v1/voice/synthesize` returns HTTP `200` with `ai_generated: true`, `ai_generated_label: "AI-generated"`, `memory_type: "generated"`, non-empty `audio_base64`, and `synthesized_audio_url`.
- `GET /api/v1/voice/audio/{audio_id}` returns HTTP `200` (`audio/wav`) with `X-Mother-AI-Generated: true`, `X-Mother-AI-Label: AI-generated`, and `X-Mother-AI-Memory-Type: generated`.
- `POST /api/v1/chat/voice` returns HTTP `200` with `transcript`, `detected_language`, `ai_text` (`responder_mode: "phase3_placeholder"`, `sources: []`), `synthesized_audio_url`, and `ai_generated: true`.

### 3. Run Multilingual Voice Benchmark Evaluation (`36` Sentences: `ta` / `en` / `ta-en`)
Run in synthetic mode (zero dataset required — generates synthetic reference audio & dataset rows in memory):
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.voice.voice_evaluator `
  --synthetic `
  --report-out data/evaluation/voice_eval_synthetic_report.json
```
Or evaluate against a curated `voice_dataset.jsonl` and clean mother reference clip:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.voice.voice_evaluator `
  --voice-dataset data/curated/mother/voice_dataset.jsonl `
  --reference-audio "<path-to-clean-mother-clip.wav>" `
  --report-out data/evaluation/voice_eval_report.json
```
**Expected outputs:** `data/evaluation/voice_eval_synthetic_report.json` (or `voice_eval_report.json`) with clean mother-only dataset metrics, per-language pass rates/RTF/RMS across `ta`, `en`, and `ta-en`, and the 6-dimension evaluation rubric (`pronunciation_accuracy`, `voice_similarity`, `naturalness`, `rhythm`, `code_switching`, `audio_artifacts`).

### 4. Run Colab / Kaggle GPU Evaluation Notebook
Open [notebooks/03_tts_voice_evaluation.ipynb](notebooks/03_tts_voice_evaluation.ipynb) in Google Colab or Kaggle (`RUNTIME = 'auto'`):
- By default (`USE_SYNTHETIC_FIXTURES = True`), the notebook auto-generates a synthetic 16 kHz mono PCM WAV reference clip and `voice_dataset.jsonl` and runs all 36 benchmark sentences as a dry run with test tones (**XTTS-v2** and **Indic-Speak** are excluded).
- When ready for live GPU cloning, run `python -m app.voice.dataset_exporter` for the persona ([commands](docs/personas.md)) and upload `data/curated/<persona>/voice_upload/` (reference WAVs with matching `.txt` transcripts) to private Drive (`MyDrive/mother_ai/`) or a private Kaggle Dataset ([full guide](docs/phase-4-voice-synthesis.md)), set `LOAD_GPU_TTS_WEIGHTS = True`, and optionally set `ENABLE_GPU_HTTP_SERVER = True` to expose `/synthesize` via `cloudflared` or `ngrok` for `VOICE_TTS_COLAB_URL`.
- **Optional local IndicF5 backup (CPU or local CUDA):** [tools/indicf5_local/README.md](tools/indicf5_local/README.md) provides a standalone loopback-only (`127.0.0.1:8020`) server matching the same `/synthesize` contract, intended for a separate isolated Python 3.10 venv (`transformers==4.49.0`, `numpy==1.26.4`). Expect slow CPU generation (~15–30+ s per short sentence on laptop CPU).

### 5. Run Phase 4 & Full Test Suite
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## Phase 5 — How to Run / Operate (Angular UI)

Full behaviour and limits: [docs/phase-5-angular-ui.md](docs/phase-5-angular-ui.md)

The **Conversation** and **Evaluation** screens are built. Memory Archive and Recording Library are planned.

**Required:** Node.js `20.19+`, `22.12+` or `24+`, and the Phase 3 backend running on `127.0.0.1:8000` with MongoDB and Qdrant.

```powershell
cd frontend
npm install
npm start
```

**Verification check:** open `http://127.0.0.1:4200`, ask a question, and expect a reply with a **View sources** button, or "No matching memory found". Then open **Evaluation** (`/evaluation`) to see the scores of the reports saved in `data/evaluation/`.

Voice input needs a speech recognition backend (`VOICE_ASR_COLAB_URL`, or `faster-whisper` installed) and `VOICE_CHAT_RESPONDER=phase3`. Without them the screen says what is missing.

Run the UI tests:
```powershell
cd frontend
npm test -- --watch=false
```

---

## Privacy Rules
- Never commit anything under `data/raw/`, `data/intermediate/`, `data/curated/`, `data/evaluation/`, `data/archive/`, or `.env`.
- Keep original `.mp3` files and WhatsApp `.txt` exports read-only.
- Keep your Google Drive pilot folder private and do not share Colab notebook outputs publicly.
