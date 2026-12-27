# Phase 5 — Angular Application (Single-User UI)

**Timeline:** Weeks 9–10  
**Goal:** Build a clean, private local web interface connected to FastAPI for chatting, searching real memories, reviewing/correcting recordings, and inspecting model evaluations.

---

## Status

| Screen | Status |
| :--- | :--- |
| Conversation | Built |
| Memory Archive | Planned |
| Recording Library | Planned |
| Evaluation Dashboard | Planned |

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

### 1. Conversation (built)

```mermaid
flowchart LR
    T["Typed message"] -->|"POST /chat"| R["Reply labelled AI-generated"]
    M["Speak, then Send recording"] -->|"POST /chat/voice"| R
    R --> C["Numbered citations + View sources"]
    C -->|"GET /conversations/{id}"| P["Source panel:<br/>every turn in the cited window"]
    R -->|"POST /voice/synthesize"| L["Listen"]
```

- **Text:** Enter sends, Shift+Enter adds a line. Enter does not send while a Tamil input method is composing a word. The language can be detected or chosen.
- **Voice:** **Speak** starts recording; **Send recording** or **Discard** ends it. Clips are not saved by the browser.
- **Citations:** `[conversation | segment | time]` in a reply becomes a numbered button that opens that source.
- **Source panel:** shows speaker, date, recording timestamps and Verified / Not verified. The API's `snippet` holds only the first turn of a cited window, so the panel loads the whole window. If that fails, it shows the snippet.
- **Listen:** reads the reply without citations (2,000 characters at most).
- **Reload:** the conversation is kept in `sessionStorage`, so it survives a reload and is dropped when the tab closes. **New conversation** clears it and starts a new `session_id`. Replies stay in MongoDB `chat_history` either way.

What the screen says when something is not set up:

| Situation | Behaviour |
| :--- | :--- |
| MongoDB or Qdrant is down | Banner naming the service |
| Backend is down, or the LLM returns an error | Error under the message with **Try again** |
| ASR is `local_fallback` | It returns a fixed sample sentence, so the transcript and its reply are not shown; an error explains the setup |
| TTS is `local_fallback` | Audio plays with a note that it is a test tone |
| `VOICE_CHAT_RESPONDER=placeholder` | Reply shows a note that voice is not connected to memories |

**Persona switcher (Amma / Sister):** the header buttons come from `GET /api/v1/personas`. Each persona keeps its own messages and backend session. Switching stops audio and recording and closes the source panel; an answer still on its way arrives in the conversation that asked for it. **New conversation** clears only the open persona. See [personas.md](personas.md).

Current limits:
- `POST /chat/voice` takes no `session_id`, so a voice message cannot refer to earlier messages, and later typed messages do not see it.
- Sources cannot play the original call; no endpoint serves original audio yet.

| File | Purpose |
| :--- | :--- |
| `frontend/src/app/chat/` | Conversation screen and source panel |
| `frontend/src/app/core/chat-api.ts` | Backend calls and response types |
| `frontend/src/app/core/conversation.ts` | Messages and session of each persona, saving and restoring |
| `frontend/src/app/core/citations.ts` | Turns citations into source numbers |
| `frontend/src/app/core/voice-recorder.ts` | Microphone recording |
| `frontend/proxy.conf.json` | Forwards `/api` to FastAPI, so no CORS setup is needed |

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
cd frontend
npm install
npm start
```
Open `http://127.0.0.1:4200` with the backend running on `127.0.0.1:8000`. Angular 21 is used because Angular 22 needs Node.js 24.15 or later.

Tests and production build:
```powershell
npm test -- --watch=false
npm run build
```

## Security (Single-User Local)
- Bind dev server and backend strictly to `127.0.0.1`.
- Do not expose MongoDB (`27017`) or Qdrant (`6333`) ports outside localhost.
- Optional simple local passphrase gate if accessing from another device on LAN.

## Exit Criteria
- All 4 screens work end-to-end against live FastAPI + MongoDB + Qdrant.
- Every AI response lets you inspect the underlying verified memory or see that none was found.
- Transcript corrections made in the Recording Library persist cleanly.
