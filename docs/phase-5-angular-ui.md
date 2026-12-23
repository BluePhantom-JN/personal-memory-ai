# Phase 5 — Angular Application (Single-User UI)

**Timeline:** Weeks 9–10  
**Goal:** Build a clean, private local web interface connected to FastAPI for chatting, searching real memories, reviewing/correcting recordings, and inspecting model evaluations.

---

## Architecture

```mermaid
flowchart TB
    subgraph Angular["Angular App (frontend/ — localhost:4200)"]
        S1["Conversation Screen<br/>Text + Mic + Audio Player<br/>Inline Source Drawer + AI Badge"]
        S2["Memory Archive Screen<br/>Hybrid Search + Filters<br/>(category, language, verified)"]
        S3["Recording Library Screen<br/>Play Original .mp3 + Timestamped<br/>Transcript Editor & Speaker Map"]
        S4["Evaluation Dashboard<br/>ASR WER/CER, RAG Recall@K/MRR,<br/>Model & Voice Scores"]
    end
    S1 & S2 & S3 & S4 <-->|"REST API"| API["FastAPI (127.0.0.1:8000)"]
```

## Screens & Key Features

### 1. Conversation
- Text input + microphone push-to-talk for Tamil/English.
- AI audio player clearly badged **AI-generated**.
- Clickable **"View Sources"** panel showing the exact verified recording snippet, timestamps, and WhatsApp message behind each response.

### 2. Memory Archive
- Connects to `GET /api/v1/memories/search`.
- Filter by category (`career`, `family`, `advice`, `childhood`, etc.), language (`ta` / `en` / `ta-en`), source type (`audio` / `whatsapp`), and confidence (`verified` / `derived`).

### 3. Recording Library
- Browse original `.mp3` calls and WhatsApp conversations.
- Audio playback synced to speaker-turn timestamps.
- Inline editor to fix transcripts and confirm speaker mapping (`mother` / `son`) with `verified: true` flag saved back to MongoDB.

### 4. Evaluation Dashboard
- Connects to `GET /api/v1/evaluation/results`.
- Displays side-by-side metrics across ASR models, RAG configs, LLM experiments (1 vs 2 vs 3), and TTS candidates.

## Setup (Local Machine)
```powershell
npm install -g @angular/cli
cd frontend
ng new mother-ai-ui --routing --style=scss
```

## Security (Single-User Local)
- Bind dev server and backend strictly to `127.0.0.1`.
- Do not expose MongoDB (`27017`) or Qdrant (`6333`) ports outside localhost.
- Optional simple local passphrase gate if accessing from another device on LAN.

## Exit Criteria
- All 4 screens work end-to-end against live FastAPI + MongoDB + Qdrant.
- Every AI response lets you inspect the underlying verified memory or see that none was found.
- Transcript corrections made in the Recording Library persist cleanly.
