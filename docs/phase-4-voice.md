# Phase 4 — Voice Intelligence (ASR & TTS Evaluation)

**Timeline:** Weeks 7–8  
**Goal:** Add request-response voice interaction (speak → transcribe → RAG + LLM → synthesize Tamil/English audio) using an eligible, explicitly evaluated voice model.

---

## Architecture

```mermaid
flowchart LR
    MIC["User Audio<br/>(Mic / Upload)"] --> EP["POST /api/v1/chat/voice"]
    EP --> ASR["ASR (faster-whisper)<br/>Speech -> Text + Language"]
    ASR --> CORE["Phase 3 Engine<br/>(RAG + LLM + Validator)"]
    CORE --> TXT["Validated Text + Sources"]
    TXT --> TTS["TTS Engine (tts.py)<br/>IndicF5 / Indic-Speak<br/>(Colab GPU Endpoint)"]
    TTS --> WAV["AI-Generated Audio Response"]
    WAV --> PLAYER["Angular Audio Player<br/>(Labelled AI-generated)"]
```

## How It Works

### 1. Prepare & Measure Mother-Only Voice Dataset
- From `data/curated/<persona>/voice_dataset.jsonl`, keep **only**:
  - Verified `speaker == "mother"`
  - No overlapping speech from `son`
  - Clean audio (low noise, no clipping)
- Measure **actual usable minutes** (10+ hrs raw calls typically yield 10–30% clean single-speaker audio).

### 2. Separate Tamil & English TTS Evaluation
> Note: **XTTS-v2 does not support Tamil** and is excluded as a default.

Evaluate on **Google Colab GPU** (`notebooks/03_tts_voice_evaluation.ipynb`):
- **IndicF5** — Tamil-capable reference-audio TTS candidate.
- **Indic-Speak** — excluded: preset speakers only, no voice cloning.
- **Third-party APIs (e.g., ElevenLabs)** — evaluate *only* if consent/eligibility rules are satisfied.

### 3. Fixed 30–50 Sentence Evaluation Set
Test every candidate on the exact same sentences:
- Everyday Tamil
- Tamil-English mixed (code-switched)
- English sentences
- Questions and longer sentences
Score: **pronunciation accuracy**, **voice similarity**, **naturalness**, **rhythm**, **code-switching**, and **audio artifacts**.

### 4. Request-Response API First
Start with simple HTTP request-response (add WebSockets/streaming only after core voice flow is solid):
- `POST /api/v1/chat/voice` — audio in → transcript + AI text + sources + synthesized audio URL out. Controlled by `VOICE_CHAT_RESPONDER`: defaults to `placeholder` (`PlaceholderPhase3Responder`, no DB/LLM required); set `VOICE_CHAT_RESPONDER=phase3` to route through `Phase3VoiceChatResponder` (Phase 3 RAG + LLM + validator, `responder_mode: "phase3_rag_llm"`; citation IDs are returned in `sources` but not spoken, and an offline MongoDB/Qdrant returns `503`).
- `POST /api/v1/voice/synthesize` — text in → audio out

## Safeguards
- Every generated audio clip carries metadata and UI badge: **AI-generated**.
- Original `.mp3` recordings are never modified or overwritten.

## Plan & Deliverables
1. `backend/app/voice/asr.py`, `tts.py`, `voice_evaluator.py`
2. `notebooks/03_tts_voice_evaluation.ipynb`
3. 30–50 sentence Tamil/English voice benchmark table
4. Endpoints: `POST /api/v1/chat/voice`, `POST /api/v1/voice/synthesize`

## Exit Criteria
- End-to-end voice query → RAG → synthesized reply works reliably.
- Voice benchmark scores documented for Tamil, English, and mixed sentences.
- Generated speech is clearly labelled AI-generated in API payloads.
