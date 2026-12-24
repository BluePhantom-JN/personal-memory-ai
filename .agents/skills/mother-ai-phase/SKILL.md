---
name: mother-ai-phase
description: >-
  Guides implementing, verifying, and documenting each phase of the Mother AI project
  (d:\1\python\mano). Always use this skill when implementing any phase (Phase 0–6),
  adding ingestion/RAG/LLM/voice/UI modules, or updating operational documentation.
  Enforces privacy rules, local-CPU vs Google Colab GPU split, unit testing, and
  updating README.md after every phase implementation with exact operating steps.
---

# Mother AI Phase Implementation Skill

Follow this checklist whenever implementing or extending a phase in `d:\1\python\mano`.

## 1. Environment & Project Constraints
- **Local machine:** Windows, Intel Core i7-8650U, 16 GB RAM, CPU-only (~183 GB free). Run FastAPI, MongoDB, Qdrant, FFmpeg normalization, and Angular UI locally.
- **Google Colab (GPU):** Put heavy ML workloads (`pyannote.audio`, `faster-whisper`, AI4Bharat Indic ASR, `IndicF5`/`Indic-Speak` TTS, optional `QLoRA` fine-tuning) in `notebooks/*.ipynb`.
- **Raw data:** 2-speaker `.mp3` calls (`DEFAULT_NUM_SPEAKERS=2`) and WhatsApp `.txt` exports. Keep `data/raw/` strictly read-only.
- **Single-user privacy:** Bind MongoDB (`27017`), Qdrant (`6333`), FastAPI (`8000`), and Angular (`4200`) to `127.0.0.1` only. Never commit `.env`, `data/raw/**`, `data/intermediate/**`, `data/curated/**`, or model weights.
- **Evidence rules:** Never overwrite `text_original`. Never treat AI-generated responses (`memory_type: "generated"`) as verified memories.

## 2. Before Implementing a Phase
1. Read the matching phase doc under `docs/phase-*.md`.
2. Keep local Python dependencies CPU-friendly (`backend/requirements-core.txt`). Make optional/heavy imports lazy inside functions or CLIs when possible so standalone scripts and tests remain easy to run.
3. Preserve modular boundaries:
   - `backend/app/ingestion/` — inventory, FFmpeg audio prep, WhatsApp parser, validators
   - `backend/app/memory/` — chunking, embeddings, hybrid retrieval, memory manager
   - `backend/app/intelligence/` — LLM client, `personality.yaml`, prompt builder, response validator
   - `backend/app/voice/` — ASR, TTS client, voice evaluator
   - `backend/app/database/` — MongoDB & Qdrant adapters
   - `notebooks/` — Google Colab GPU notebooks

## 3. Verification Checklist (Every Phase)
1. Run `python -m py_compile` on all new/changed Python files.
2. Validate any `.ipynb` files as valid JSON.
3. Write/update pytest unit tests under `backend/tests/` using synthetic `tmp_path` fixtures (never real personal data).
4. Run `pytest` with `$env:PYTHONPATH="backend"` and confirm all tests pass.
5. Check `git status --short` to verify no personal data, audio, transcripts, or `.env` files are tracked.

## 4. Mandatory Documentation Update (After Every Phase)
**ALWAYS update `README.md` at the repo root immediately after completing a phase implementation.** Include:
- Updated phase status in a concise status table (linking to `docs/phase-*.md`).
- A dedicated **"Phase N — How to Run / Operate"** section containing:
  - Exact PowerShell commands to run the new scripts/services/tests
  - Required inputs and expected output file paths
  - Any Google Colab steps (if the phase adds a notebook)
  - A quick verification check (expected output or endpoint URL)
- Keep `docs/README.md` status table consistent with `README.md`.
