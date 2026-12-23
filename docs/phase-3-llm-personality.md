# Phase 3 — LLM & Personality Engine

**Timeline:** Weeks 5–6  
**Goal:** Deliver a working, grounded, Tamil/English text-based Mother AI prototype with source citations and strict hallucination controls.

---

## Architecture

```mermaid
flowchart TB
    U["User Message (ta / en / ta-en)"] --> CHAT["POST /api/v1/chat"]
    CHAT --> RET["Phase 2 Hybrid RAG<br/>(Retrieve Verified Memories)"]
    SYS["System Safety Rules<br/>(No invented memories,<br/>AI disclosure)"] --> PB["prompt_builder.py"]
    PER["personality.yaml<br/>(Observed style, language rules)"] --> PB
    RET --> PB
    HIST["Recent Chat Turns"] --> PB
    PB --> LLM["LLM Client (llm.py)<br/>(Qwen / Llama / Gemma<br/>API or Colab GPU)"]
    LLM --> VAL["response_validator.py<br/>(Citation check, fallback if<br/>no memory match, AI badge)"]
    VAL --> SAVE[("MongoDB: chat_history<br/>(marked memory_type: generated)")]
    VAL --> OUT["JSON Response + Sources"]
```

## How It Works

### 1. Version-Controlled `personality.yaml`
Stores documented communication patterns (not psychological assumptions):
- Supported languages: `tamil`, `english`, `tamil_english_mixed`
- Observed response style & vocabulary grounded in verified conversations
- Memory rules: `use_verified_memories: true`, `cite_original_sources: true`, `invent_personal_history: false`
- Disclosure rules: `disclose_ai_identity: true`, `do_not_claim_consciousness: true`

### 2. Prompt Construction
Every LLM call cleanly separates four blocks:
1. **System instructions** (grounding, safety, honest uncertainty)
2. **Personality configuration** (language switching, tone, verbosity)
3. **Retrieved memories** (verbatim verified turns + `conversation_id`s)
4. **Current conversation turn**

### 3. Response Validation (`response_validator.py`)
- If retrieval confidence is below threshold, forces an honest response: *"I could not find a recorded conversation about that."*
- Attaches exact `sources[]` (`conversation_id`, `segment_id`, timestamps, snippet) for inspection via `GET /api/v1/chat/{id}/sources`.
- Persists AI responses with `memory_type: "generated"` so they never pollute the verified memory archive.

### 4. Model Selection (Benchmark, Don't Guess)
Evaluate candidate multilingual LLMs (**Qwen**, **Llama**, **Gemma**) on the same Tamil-English test set for:
- Tamil grammar and natural code-switching
- Groundedness (does not fabricate memories)
- Latency and hosting cost / Colab compatibility

## Plan & Deliverables
1. `backend/app/intelligence/personality.py` + `personality.yaml`
2. `backend/app/intelligence/llm.py` (pluggable provider interface: hosted API / OpenAI-compatible Colab endpoint / future local)
3. `backend/app/intelligence/prompt_builder.py`
4. `backend/app/intelligence/response_validator.py`
5. Endpoints: `POST /api/v1/chat`, `GET /api/v1/chat/{id}/sources`
6. Save Experiment 1 (no RAG) and Experiment 2 (with RAG) baseline outputs on `response_test.jsonl`.

## Exit Criteria
- Text chat responds naturally in Tamil, English, and Tamil-English mixed queries.
- Unanswerable test questions reliably return "not found" instead of hallucinated memories.
- Every memory-backed claim exposes inspectable original sources.
