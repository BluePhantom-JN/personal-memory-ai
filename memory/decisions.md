# Decisions Log

Append-only record of permanent architectural, workflow, and policy choices.

- **Single-user local-first privacy:** Bind MongoDB (`27017`), Qdrant (`6333`), FastAPI (`8000`), and Angular (`4200`) to `127.0.0.1` only. Keep `data/raw/` read-only and gitignore all personal data (`data/**`), `.env`, and model weights (`models/**`). *(Source: `README.md`, `.gitignore`, `.agents/skills/mother-ai-phase/SKILL.md`)*
- **Local CPU vs. GPU offload split:** Run API, DBs, FFmpeg normalization, and UI on local CPU (16 GB RAM). Place heavy ML (`pyannote.audio` 2-speaker diarization, ASR benchmarking/batching, TTS evaluation, optional QLoRA) in Colab/Kaggle notebooks under `notebooks/`. *(Source: `README.md`, `docs/README.md`)*
- **Evidence-first & AI-generated labeling:** Preserve `text_original` immutably. Never index AI-generated outputs (`memory_type: "generated"`) as factual memories in Qdrant; label generated text and audio outputs explicitly as `AI-generated`. *(Source: `README.md`, `.agents/skills/mother-ai-phase/SKILL.md`)*
- **Modular monolith boundaries:** Keep backend domains separated across `backend/app/ingestion/`, `memory/`, `intelligence/`, `voice/`, and `database/`, with lazy imports for heavy/optional dependencies. *(Source: `docs/README.md`, `.agents/skills/mother-ai-phase/SKILL.md`)*
- **Fine-tuning deploy gate (Phase 6):** Use only verified `mother` turns as `assistant` training targets; adopt LoRA/QLoRA (Exp 3) only if it beats Hybrid RAG + personality (Exp 2) on groundedness and style without increasing hallucinations. *(Source: `docs/phase-6-finetuning-eval.md`)*
- **Angular 21 for Phase 5 frontend:** Pin to Angular 21 because Angular 22 requires Node.js `24.15+`. *(Source: `docs/phase-5-angular-ui.md`)*
- **2026-12-27 — Tracked rolling session summary:** Save the `session-summary` skill at `.agents/skills/session-summary/SKILL.md` and track `memory/` (`project-summary.md`, `handoff.md`, `decisions.md`) in Git, strictly excluding private data, transcripts, secrets, Drive IDs, and private tunnel URLs. *(User decision in chat)*
- **2026-12-31 — Companion conversation mode:** `mother` and `sister` reply in first person, in their own spoken style, instead of reporting past conversations. The AI-generated label, honest identity answers, and blocked human/mother claims stay. Evaluation keeps `recall` mode. *(User request in chat)*
