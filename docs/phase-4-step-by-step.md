# Phase 4 — Step-by-Step Voice Guide (Outline, Usage, `.wav` Sample Input & GPU Connection)

Operational walkthrough for running Phase 4 multilingual (**Tamil `ta`**, **English `en`**, and **code-switched `ta-en`**) voice synthesis, speech recognition, `/chat/voice`, and voice evaluation on branch `feat/phase-4-voice` while Phase 2 and Phase 3 remain on hold.

See [phase-4-voice.md](phase-4-voice.md) for the high-level architecture and exit criteria, and [README.md](../README.md) for the repository quickstart.

---

## 1. Full Outline of Phase 4

| Component | File | Purpose |
| :--- | :--- | :--- |
| **Voice API Router** | [voice.py](../backend/app/api/v1/voice.py) | Exposes `POST /api/v1/voice/synthesize`, `GET /api/v1/voice/audio/{audio_id}`, and `POST /api/v1/chat/voice`. |
| **Pydantic Schemas** | [voice.py](../backend/app/schemas/voice.py) | Validates payloads (`VoiceSynthesizeRequest`, `VoiceSynthesizeResponse`, `VoiceChatResponse`, `BenchmarkSentence`, `VoiceEvaluationRubricScores`). |
| **TTS Engine & CLI** | [tts.py](../backend/app/voice/tts.py) | `LocalFallbackTTSBackend` (local CPU acoustic fallback), `ColabHTTPTTSBackend` (remote GPU `IndicF5` / `Indic-Speak` HTTP client), `save_synthesized_audio`, and `python -m app.voice.tts` CLI. `XTTS-v2` is excluded (no Tamil support). |
| **ASR Engine** | [asr.py](../backend/app/voice/asr.py) | `LocalFallbackASRBackend` (offline CPU dev fallback), lazy-imported `FasterWhisperASRBackend`, and `ColabHTTPASRBackend`. |
| **Phase 3 Placeholder** | [chat_responder.py](../backend/app/voice/chat_responder.py) | `BaseVoiceChatResponder` and `PlaceholderPhase3Responder` (`responder_mode: "phase3_placeholder"`, `sources: []`) so `/chat/voice` works while Phase 3 RAG/LLM is on hold. |
| **Audio Utilities & Guards** | [audio_utils.py](../backend/app/voice/audio_utils.py) | Normalizes audio to 16 kHz mono 16-bit PCM WAV (stdlib resampling + FFmpeg fallback), enforces 25 MB bounded reads (`voice_max_upload_bytes`), and blocks writes under `data/raw/` via `assert_safe_output_path`. |
| **Dataset & Benchmark Evaluator** | [voice_evaluator.py](../backend/app/voice/voice_evaluator.py) | Measures clean `mother`-only duration from `voice_dataset.jsonl` and runs the 36-sentence benchmark (`12 ta`, `12 en`, `12 ta-en`) across 6 rubric dimensions (`pronunciation_accuracy`, `voice_similarity`, `naturalness`, `rhythm`, `code_switching`, `audio_artifacts`). |
| **GPU Eval & Server Notebook** | [03_tts_voice_evaluation.ipynb](../notebooks/03_tts_voice_evaluation.ipynb) | Google Colab / Kaggle GPU notebook (`RUNTIME = 'auto'`) for dataset measurement, 36-sentence evaluation, synthetic fixture mode, and optional GPU `/synthesize` HTTP server. |
| **App Config & DI** | [config.py](../backend/app/core/config.py), [deps.py](../backend/app/api/deps.py), [main.py](../backend/app/main.py) | `VOICE_*` settings, dependency injection, and HTTP `400`/`413`/`415`/`503` error handlers. |
| **Automated Tests** | [test_voice_engine.py](../backend/tests/test_voice_engine.py), [test_voice_api.py](../backend/tests/test_voice_api.py) | 29 Phase 4 tests covering voice engine, CLI, evaluator, notebook structure, and API endpoints. |

### Built-in Safeguards
- **Mandatory AI-generated labelling:** Every API JSON payload and sidecar `.json` sets `ai_generated: true`, `ai_generated_label: "AI-generated"`, and `memory_type: "generated"`. Raw WAV HTTP responses carry headers `X-Mother-AI-Generated: true`, `X-Mother-AI-Label: AI-generated`, and `X-Mother-AI-Memory-Type: generated`.
- **Read-only raw data:** Reference audio files are opened strictly read-only (`"rb"`), and `assert_safe_output_path` rejects any output targeting `data/raw/`.

---

## 2. How to Use Phase 4 (Local CPU & FastAPI)

> **Important note on local CPU vs. GPU cloning:** On local CPU (`local_fallback`), `LocalFallbackTTSBackend` extracts your reference clip's pitch and loudness and generates a **synthetic acoustic tone/cadence WAV** (useful for end-to-end pipeline and playback testing). To hear **real neural voice cloning** of your mother's voice (`IndicF5`), connect the Colab/Kaggle GPU notebook in **Section 4**.

### A. Quickest Way — CLI Synthesis
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.voice.tts `
  --text "காலை வணக்கம், நல்லா தூங்கினீங்களா?" `
  --language auto `
  --out data/intermediate/voice_outputs/test_reply.wav
```
This writes both `data/intermediate/voice_outputs/test_reply.wav` and `data/intermediate/voice_outputs/test_reply.json` and prints a JSON summary.

### B. FastAPI Server (`127.0.0.1:8000`)
Start the backend (no MongoDB, Qdrant, or Phase 3 LLM required for voice endpoints):
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

1. **Text → Voice (`POST /api/v1/voice/synthesize`)**
   ```powershell
   $synth = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/voice/synthesize" `
     -ContentType "application/json" `
     -Body '{"text":"Good morning, please have your breakfast.","language":"en","response_format":"json"}'

   # Download the generated WAV for playback
   Invoke-WebRequest -Uri ("http://127.0.0.1:8000" + $synth.synthesized_audio_url) `
     -OutFile "data/intermediate/voice_outputs/api_reply.wav"
   ```
   - Set `"response_format": "wav"` to receive raw `audio/wav` bytes directly in the `POST` response instead of JSON.

2. **Voice → Transcript → Placeholder Reply → Voice (`POST /api/v1/chat/voice`)**
   ```powershell
   curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/chat/voice" `
     -F "audio=@data/intermediate/voice_outputs/api_reply.wav" `
     -F "language=auto"
   ```
   Returns `transcript`, `detected_language`, `ai_text` (`responder_mode: "phase3_placeholder"`, `sources: []`), `synthesized_audio_url`, `audio_base64`, and `ai_generated: true`.

### C. Run the 36-Sentence Benchmark Evaluator
```powershell
$env:PYTHONPATH="backend"
# Synthetic dry-run (no dataset required)
.\.venv\Scripts\python.exe -m app.voice.voice_evaluator `
  --synthetic `
  --report-out data/evaluation/voice_eval_synthetic_report.json
```

### D. Run Tests
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## 3. How to Input Your Audio `.wav` Sample

You can pass a clean sample clip of your mother's voice (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.opus`, `.flac`, or `.webm`, up to `25 MB`). Any non-16kHz/stereo WAV is normalized in pure Python; compressed formats like `.mp3` are converted automatically via `ffmpeg` on `PATH`.

Choose any of these 4 ways to supply it (without modifying your original file):

1. **CLI `--ref` (or `--reference-audio`) flag:**
   ```powershell
   $env:PYTHONPATH="backend"
   .\.venv\Scripts\python.exe -m app.voice.tts `
     --text "நேரத்துக்கு சாப்பிட்டு தண்ணி குடிங்க." `
     --ref "D:\1\python\project-tree\data\intermediate\mother_sample.wav" `
     --language ta `
     --out data/intermediate/voice_outputs/mother_test.wav
   ```

2. **Multipart file upload (`reference_audio`) in HTTP requests:**
   ```powershell
   # Works on both /api/v1/voice/synthesize and /api/v1/chat/voice
   curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/voice/synthesize" `
     -F "text=Morning coffee ready-ஆ?" `
     -F "language=ta-en" `
     -F "reference_audio=@data/intermediate/mother_sample.wav" `
     -F "reference_text=<exact words spoken in the clip>" `
     -o data/intermediate/voice_outputs/uploaded_ref_out.json
   ```

3. **Local file path field (`reference_audio_path`) in API JSON or form:**
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/voice/synthesize" `
     -ContentType "application/json" `
     -Body '{"text":"Take care today.","language":"en","reference_audio_path":"D:/1/python/project-tree/data/intermediate/mother_sample.wav"}'
   ```

4. **Default reference clip in `.env` (used automatically whenever a request omits a clip):**
   ```ini
   VOICE_REFERENCE_CLIPS={"mother":"mother_ref_01","sister":"sister_ref_02"}
   ```
   These are clip names in each persona's `voice_upload/` folder ([details](personas.md#choose-the-reference-clip)). The older `VOICE_DEFAULT_REFERENCE_AUDIO` takes a path and applies to `mother` only. The command-line tools read only the older setting or `--ref`.

> **Reference transcript:** `IndicF5` needs the exact words spoken in the clip. Save them as a `.txt` file with the same name next to the clip, or pass `--ref-text` (CLI) or `reference_text` (API). Uploaded clips always need `reference_text`.

> **Precedence order:** uploaded `reference_audio` > `reference_audio_path` > `VOICE_REFERENCE_CLIPS` > `VOICE_DEFAULT_REFERENCE_AUDIO` (`mother` only) > the persona's first `<speaker>_ref_*.wav` > no-reference fallback. Without a clip, `sister` is refused on cloning backends ([personas.md](personas.md)).

---

## 4. How to Connect GPU (Google Colab or Kaggle)

Heavy voice-cloning synthesis (`IndicF5`) runs in [03_tts_voice_evaluation.ipynb](../notebooks/03_tts_voice_evaluation.ipynb) on a remote GPU and exposes a `POST /synthesize` tunnel that your local backend/CLI calls via `ColabHTTPTTSBackend`.

### Step 1 — Set Up Colab or Kaggle
- **Google Colab:**
  1. Upload [03_tts_voice_evaluation.ipynb](../notebooks/03_tts_voice_evaluation.ipynb) and select a **GPU runtime** (`T4` / `L4` / `A100`).
  2. Add your Hugging Face token as `HF_TOKEN` in **Colab Secrets** (needed for gated `ai4bharat/IndicF5` weights).
  3. *(Optional)* Upload a clean single-speaker mother `.wav` clip (named matching `*mother*ref*.wav`, e.g., `mother_ref.wav`) and/or `voice_dataset.jsonl` to **Private Google Drive** under `MyDrive/mother_ai/`. If omitted and `USE_SYNTHETIC_FIXTURES = True`, Cell 1 generates synthetic fixtures automatically.
- **Kaggle:**
  1. Import the notebook, set Accelerator to **GPU**, and turn **Internet On**.
  2. Attach `HF_TOKEN` under **Add-ons → Secrets**.
  3. Set `GDRIVE_LINK` in Cell 1 to a Google Drive zip or folder, or attach a **Private** Kaggle Dataset, containing `*mother*ref*.wav` / `voice_dataset.jsonl` (or leave `USE_SYNTHETIC_FIXTURES = True`).

### Step 2 — Enable GPU Weights & Remote HTTP Server in Cell 1
In **Cell 1** of [03_tts_voice_evaluation.ipynb](../notebooks/03_tts_voice_evaluation.ipynb), set:
```python
LOAD_GPU_TTS_WEIGHTS = True
ENABLE_GPU_HTTP_SERVER = True
TUNNEL_PROVIDER = 'ngrok'         # fixed URL; or 'cloudflared' (no account, but a new URL each run)
NGROK_DOMAIN = '<your-name>.ngrok-free.dev'
```
**One-time ngrok setup (keeps the URL the same every session):**
1. Create a free account at https://ngrok.com and copy your authtoken from the dashboard.
2. Copy your domain from the dashboard's **Domains** page and set it as `NGROK_DOMAIN`.
3. Add the authtoken as the `NGROK_AUTHTOKEN` secret in Kaggle (**Add-ons → Secrets**) or Colab. Never paste it into the notebook.
4. Set `VOICE_TTS_COLAB_URL=https://<your-name>.ngrok-free.dev/synthesize` in `.env`, then run `docker compose -f docker/docker-compose.yml up -d`.

After that, only the notebook has to be started for voice. Anyone who knows the URL can call the server while it runs, so do not share it, and stop the session when you finish.

*(Note: Cell 4 installs `IndicF5` in its own environment and stops with an error if it cannot load. It needs a real `*mother*ref*.wav` clip with a same-named `.txt` transcript; create both with `python -m app.voice.dataset_exporter`. `Indic-Speak` is excluded because it cannot clone voices.)*

Run Cells **1–7**. Cell 7 launches FastAPI (`GET /health`, `POST /synthesize`) inside the GPU runtime and prints the full `/synthesize` URL to use as `VOICE_TTS_COLAB_URL`.

### Step 3 — Connect Your Local Machine to the GPU URL
Use the printed URL, which already ends in `/synthesize`:

- **Option 1 — Direct CLI call:**
  ```powershell
  $env:PYTHONPATH="backend"
  .\.venv\Scripts\python.exe -m app.voice.tts `
    --text "காலை வணக்கம், நல்லா தூங்கினீங்களா?" `
    --ref "D:\1\python\project-tree\data\intermediate\mother_sample.wav" `
    --language ta `
    --backend indicf5 `
    --colab-url "https://<your-tunnel-url>/synthesize" `
    --out data/intermediate/voice_outputs/mother_cloned.wav
  ```

- **Option 2 — Connect to local FastAPI (`.env` or PowerShell env vars):**
  ```powershell
  $env:VOICE_TTS_COLAB_URL="https://<your-tunnel-url>/synthesize"
  $env:VOICE_TTS_BACKEND="auto"       # auto selects ColabHTTPTTSBackend whenever VOICE_TTS_COLAB_URL is set
  $env:VOICE_TTS_MODEL="indicf5"
  $env:VOICE_TTS_TIMEOUT_SECONDS="120"

  .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
  ```
  Every call to `POST /api/v1/voice/synthesize`, `POST /api/v1/chat/voice`, or `app.voice.voice_evaluator` now routes synthesis to your GPU `IndicF5` endpoint.

### Optional — Connecting GPU or Local `faster-whisper` for ASR
- **Remote ASR server:** If you host a GPU ASR endpoint accepting `POST` multipart `file` + `language_hint` and returning `{"text", "language", "confidence", "segments"}`, set `VOICE_ASR_COLAB_URL=https://<your-asr-url>/asr` (note: Cell 7 of `03_tts_voice_evaluation.ipynb` only hosts `/synthesize`).
- **Local `faster-whisper`:** If `faster-whisper` is installed in `.venv`, `VOICE_ASR_BACKEND=auto` picks it up automatically, or force it with `VOICE_ASR_BACKEND=faster_whisper` and `VOICE_ASR_MODEL_SIZE=medium`.
