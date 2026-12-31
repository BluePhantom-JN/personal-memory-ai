# Mother AI — Architecture, Working & Complete Phase Plan

This folder documents the full end-to-end engineering plan for **Mother AI**, a private, single-user, multilingual (Tamil / English / Tamil-English mixed) personal memory AI built from verified `.mp3` call recordings (2 speakers) and WhatsApp `.txt` exports.

---

## 1. System Architecture

```mermaid
flowchart TB
    subgraph Local["Local Laptop (i7-8650U, 16 GB RAM, CPU-only)"]
        UI["Angular UI<br/>(Conversation, Memory Archive,<br/>Recording Library, Evaluation)"]
        API["FastAPI Backend<br/>(Modular Monolith :8000)"]
        subgraph Engines["Core Engines"]
            ING["Ingestion & Validation"]
            RAG["Memory Engine (Hybrid RAG)"]
            PER["Personality & LLM Layer"]
            VOI["Voice Engine (ASR/TTS Client)"]
        end
        MONGO[("MongoDB 7<br/>127.0.0.1:27017<br/>Transcripts, Metadata,<br/>Memories, Confidence")]
        QDRANT[("Qdrant<br/>127.0.0.1:6333<br/>Dense + Sparse Hybrid<br/>BGE-M3 Vectors")]
        RAW[("data/raw/ (Read-Only)<br/>.mp3 calls + WhatsApp .txt")]
    end

    subgraph Colab["Google Colab (GPU — Private Drive)"]
        DIAR["pyannote.audio<br/>(num_speakers=2)"]
        ASR["Dual ASR Benchmark<br/>faster-whisper vs. Indic ASR"]
        TTS["TTS Evaluation<br/>IndicF5 / Indic-Speak"]
        LORA["Optional QLoRA<br/>Fine-Tuning (PEFT/TRL)"]
    end

    UI <-->|"HTTP REST (JSON / Audio)"| API
    API --> ING
    API --> RAG
    API --> PER
    API --> VOI

    RAW --> ING
    ING <-->|"Pilot / Batch WAV"| DIAR
    DIAR --> ASR
    ASR -->|"Verified JSONL"| MONGO
    MONGO --> RAG
    RAG <--> QDRANT
    RAG --> PER
    PER --> API
    VOI <--> TTS
    MONGO -.->|"Verified mother-only pairs"| LORA
    LORA -.->|"Adapter (if wins eval)"| PER
```

### Design Principles
- **Modular engines:** Memory (RAG), Personality (LLM), and Voice (ASR/TTS) are replaceable independently.
- **Evidence-first:** Original recordings and WhatsApp messages stay read-only; AI-generated answers never auto-become factual memories.
- **Privacy-first:** Single-user, `127.0.0.1`-only database bindings, strict `.gitignore` blocking all personal data.
- **Hybrid compute:** Local laptop handles API, DBs, FFmpeg normalization, and UI; Google Colab GPU handles heavy ML.

---

## 2. How It Works (End-to-End Flow)

### A. Ingestion Flow (Offline, One-Time + Incremental)
1. Raw `.mp3` files and WhatsApp `.txt` exports are placed (read-only) under `data/raw/`.
2. Local script inventories every file (hash, duration, format, quality metrics) and normalizes audio via FFmpeg to `16 kHz, mono, 16-bit PCM WAV`.
3. A **30–60 minute pilot** is processed in Google Colab: `pyannote.audio` (`num_speakers=2`) separates speaker turns, then `faster-whisper` and AI4Bharat Indic ASR transcribe them for side-by-side comparison.
4. You map `SPEAKER_00` / `SPEAKER_01` to `mother` / `son` and manually verify pilot transcripts.
5. Full 10+ hour archive is transcribed using the winning ASR model and loaded into MongoDB (`conversations`, `segments`, `memories`).
6. Conversational windows (3–8 turns) are embedded with **BGE-M3** (dense + lexical) and indexed in Qdrant.

### B. Text Conversation Flow (Runtime)
1. User sends a Tamil, English, or mixed question to `POST /api/v1/chat`.
2. System detects language, normalizes the query, and runs **hybrid search** (semantic + keyword) in Qdrant with metadata filters.
3. Top relevant conversational windows and verified mother turns are fetched from MongoDB.
4. `prompt_builder` combines: system rules + `personality.yaml` + retrieved memories + current turn.
5. LLM generates a response; `response_validator` checks groundedness, blocks invented memories, and attaches source citations (`conversation_id`, timestamps).
6. If no strong memory matches, the AI explicitly states it cannot find a recorded conversation.

### C. Voice Conversation Flow (Runtime, Phase 4)
1. User speaks Tamil/English in Angular UI → audio uploaded to `POST /api/v1/chat/voice`.
2. ASR transcribes speech and detects language.
3. Runs the exact same RAG + LLM + validation pipeline above.
4. Eligible TTS model (`IndicF5` / `Indic-Speak`) synthesizes audio from the validated text.
5. UI plays audio (labelled **AI-generated**) alongside the text and clickable original memory sources.

---

## 3. Master 12-Week Implementation Plan

| Phase | Timeline | Goal | Document | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | Days 1–2 | Repo scaffold, Docker (MongoDB + Qdrant), FastAPI starter, privacy setup | [phase-0-setup.md](phase-0-setup.md) | Complete |
| **Phase 1** | Weeks 1–2 | Audio/text inventory, FFmpeg normalization, Colab 2-speaker diarization, dual ASR pilot, full verified dataset | [phase-1-dataset-audio.md](phase-1-dataset-audio.md) | Complete |
| **Phase 2** | Weeks 3–4 | MongoDB schemas, conversational chunking, BGE-M3 embeddings, Qdrant hybrid RAG, retrieval eval | [phase-2-memory-rag.md](phase-2-memory-rag.md) | Complete |
| **Phase 3** | Weeks 5–6 | LLM integration, `personality.yaml`, grounded prompt builder, response validator, `/chat` API | [phase-3-llm-personality.md](phase-3-llm-personality.md) | Complete |
| **Phase 4** | Weeks 7–8 | Clean mother-only voice subset, Tamil/English TTS evaluation, `/chat/voice` & `/voice/synthesize` | [phase-4-voice.md](phase-4-voice.md) | Complete |
| **Phase 5** | Weeks 9–10 | Angular UI (Conversation, Memory Archive, Recording Library, Evaluation) | [phase-5-angular-ui.md](phase-5-angular-ui.md) | In progress (Conversation and Evaluation screens done) |
| **Personas** | — | Separate memories, personality, and voice for Mom and Sister | [personas.md](personas.md) | Code complete; Sister calls not yet transcribed |
| **Phase 6** | Weeks 11–12 | Experiments 1 vs 2 vs 3, optional QLoRA fine-tuning on Colab, deploy gate & release docs | [phase-6-finetuning-eval.md](phase-6-finetuning-eval.md) | Planned |

---

## 4. Hardware & Compute Allocation

| Workload | Where It Runs | Why |
| :--- | :--- | :--- |
| File inventory & FFmpeg normalization | Local CPU | Fast I/O, keeps raw audio local |
| MongoDB + Qdrant + FastAPI + Angular | Local CPU (16 GB RAM) | Lightweight single-user services |
| `pyannote.audio` diarization (2 speakers) | Google Colab GPU | 10–30× faster than laptop CPU |
| `faster-whisper` vs. Indic ASR | Google Colab GPU | Large multilingual/Tamil models need VRAM |
| `BGE-M3` bulk embedding (10+ hrs) | Google Colab GPU (or local CPU for small sets) | One-time indexing speedup |
| LLM inference | Hosted API or quantized/Colab GPU | Local i7-8650U + UHD 620 has no VRAM |
| TTS evaluation (`IndicF5` / `Indic-Speak`) | Google Colab GPU | Neural TTS requires GPU |
| Optional `LoRA / QLoRA` fine-tuning | Google Colab GPU (T4/L4/A100) | Requires 16–24 GB VRAM |
