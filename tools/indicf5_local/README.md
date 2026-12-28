# Local IndicF5 TTS Server (Optional CPU / CUDA Backup)

Standalone loopback-only (`127.0.0.1`) HTTP server for **AI4Bharat `IndicF5`** so you can run Tamil voice cloning locally without Kaggle/Colab when needed. It speaks the exact same `/health` and `/synthesize` contract as [notebooks/03_tts_voice_evaluation.ipynb](../../notebooks/03_tts_voice_evaluation.ipynb), so the main Mother AI backend connects through its existing `ColabHTTPTTSBackend` with **zero backend code changes**.

> **Performance expectation (laptop CPU):** On `Intel Core i7-8650U` / `16 GB RAM`, CPU inference is slow (~15–30+ seconds per short sentence) and shares RAM with MongoDB, Qdrant, `bge-m3`, FastAPI, and Angular. Prefer the Kaggle/Colab GPU notebook for regular use; keep this server as a local fallback.

> **Why a separate virtual environment?** IndicF5 pins `transformers==4.49.0` and `numpy==1.26.4`, which conflict with the main backend `.venv`.

---

## 1. One-Time Setup (Isolated Python 3.10 Environment)

`tools/indicf5_local/venv/` matches `venv/` in `.gitignore`, so it will never be tracked by Git.

```powershell
# Create isolated Python 3.10 venv
py -3.10 -m venv tools/indicf5_local/venv
.\tools\indicf5_local\venv\Scripts\Activate.ps1

# Install PyTorch (CPU build; replace with CUDA wheels if running on a local NVIDIA GPU)
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# Install IndicF5 pinned dependencies + local HTTP server deps
pip install "transformers==4.49.0" "numpy==1.26.4" soundfile fastapi uvicorn python-multipart
pip install "f5_tts @ git+https://github.com/AI4Bharat/IndicF5.git"
```

Accept the model terms at https://huggingface.co/ai4bharat/IndicF5 before first run.

---

## 2. Start the Local Server (`127.0.0.1:8020`)

Set `HF_TOKEN` only in your shell session (never commit it):

```powershell
$env:HF_TOKEN = "<your-huggingface-token>"

# CPU mode (with --preload so the first synthesis request doesn't time out)
.\tools\indicf5_local\venv\Scripts\python.exe tools/indicf5_local/server.py `
  --device cpu `
  --port 8020 `
  --preload
```

Optional flags:
- `--device auto|cpu|cuda` — defaults to `auto` (CUDA if available, else CPU).
- `--model-id <repo-or-local-dir>` — defaults to `ai4bharat/IndicF5`; point to a downloaded local directory for offline use.
- `--default-ref-audio <path.wav>` — optional fallback clip (automatically reads `<path>.txt` sidecar if `--default-ref-text` is omitted).
- `--attempts 3` — retries when IndicF5 returns empty/silent audio (never silently falls back to test tones).

**Quick health check:**
```powershell
Invoke-RestMethod http://127.0.0.1:8020/health
```

---

## 3. Connect the Mother AI Backend

In `.env` (then restart FastAPI on `127.0.0.1:8000`):

```ini
VOICE_TTS_COLAB_URL=http://127.0.0.1:8020/synthesize
VOICE_TTS_TIMEOUT_SECONDS=180
VOICE_DEFAULT_REFERENCE_AUDIO=data/curated/mother/voice_upload/mother_ref_01.wav
```

Or test one sentence directly from the repo root (main `.venv`):

```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.voice.tts `
  --text "நல்லா இருக்கியா?" `
  --language ta `
  --ref data/curated/mother/voice_upload/mother_ref_01.wav `
  --backend indicf5 `
  --colab-url http://127.0.0.1:8020/synthesize `
  --out data/intermediate/voice_outputs/indicf5_local_test.wav
```

---

## 4. Privacy & Consent
- The server refuses non-loopback `--host` values (only `127.0.0.1`, `::1`, and `localhost` are allowed).
- Every synthesized response is tagged with `X-Mother-AI-Generated: true`, `X-Mother-AI-Label: AI-generated`, and `X-Mother-AI-Memory-Type: generated`.
- Only clone voices with explicit permission, and keep all reference clips and outputs out of Git.
