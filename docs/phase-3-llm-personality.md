# Phase 3 — LLM & Personality Engine

**Timeline:** Weeks 5–6  
**Status:** Complete (CPU-only `local_fallback` baseline verified; live Qwen/Llama/Gemma API or Colab GPU benchmarking is pluggable via `LLM_PROVIDER` / `LLM_BASE_URL` / `LLM_MODEL`).  
**Goal:** Deliver a working, grounded, Tamil/English text-based Mother AI prototype with source citations and strict hallucination controls.

---

## Architecture

```mermaid
flowchart TB
    U["User Message (ta / en / ta-en)"] --> CHAT["POST /api/v1/chat"]
    CHAT --> IDQ{"Direct identity<br/>question?"}
    IDQ -- "Yes" --> NOTICE["ai_identity_notices<br/>(grounded=true, abstained=false,<br/>flag: identity_disclosure)"]
    IDQ -- "No" --> HIST["MongoDB: chat_history<br/>(recent session turns)"]
    IDQ -- "No" --> RET["Phase 2 Hybrid RAG<br/>(when use_rag=true)"]
    OBS["MongoDB: personality_observations<br/>(optional evidence patterns)"] --> PB["prompt_builder.py<br/>(4 isolated blocks)"]
    SYS["System Safety Rules<br/>(no invented memories,<br/>AI disclosure)"] --> PB
    PER["personality.yaml<br/>(language & style baseline)"] --> PB
    RET --> PB
    HIST --> PB
    PB -- "no memory above<br/>min confidence: skip LLM" --> VAL
    PB --> LLM["LLM Client (llm.py)<br/>(openai_compatible / ollama /<br/>colab_http / local_fallback)"]
    LLM --> VAL["response_validator.py<br/>(abstention gate, citation check,<br/>consciousness & claim guards)"]
    NOTICE --> SAVE[("MongoDB: chat_history<br/>(always memory_type: generated,<br/>ai_generated: true)")]
    VAL --> SAVE
    SAVE --> OUT["ChatResponse JSON + Sources"]
```

## Implemented Modules

| Module | Purpose |
| :--- | :--- |
| [personality.yaml](../backend/app/intelligence/personality.yaml) | Version-controlled baseline configuration (`ta`, `en`, `ta-en` instructions, style constraints, `memory_rules`, `disclosure_rules`, localized `abstention_messages`, and `ai_identity_notices`). |
| [personality.py](../backend/app/intelligence/personality.py) | Pydantic loader (`load_personality_config`), language resolver (`resolve_response_language`), identity-question detector (`is_identity_question`), and `format_personality_block`. |
| [llm.py](../backend/app/intelligence/llm.py) | Pluggable `BaseLLMClient` with `OpenAICompatibleLLMClient` (hosted APIs, Ollama `/v1`, vLLM, or Colab tunnel serving Qwen/Llama/Gemma) and `LocalFallbackLLMClient` (deterministic CPU-only grounded extractive baseline). |
| [prompt_builder.py](../backend/app/intelligence/prompt_builder.py) | Builds four separated prompt blocks (system safety, personality configuration, retrieved memories, current turn + bounded prior history tagged `[AI-generated prior turn]`). Filters out `memory_type="generated"` results and keeps `text_original` verbatim. |
| [response_validator.py](../backend/app/intelligence/response_validator.py) | Enforces honest abstention when retrieval returns no matches or falls below `CHAT_MIN_RETRIEVAL_CONFIDENCE`, strips invalid/fabricated IDs (`conv_*`, `seg_*`, `wa_*`, `mem_*`), blocks consciousness/human-identity claims (EN & TA), blocks ungrounded memory claims in no-RAG mode, and builds verbatim `ChatSource` objects. |
| [chat_service.py](../backend/app/intelligence/chat_service.py) | `ChatService` end-to-end orchestrator, `build_chat_service`, and `Phase3VoiceChatResponder` adapter for Phase 4 `/api/v1/chat/voice`. |
| [evaluate.py](../backend/app/intelligence/evaluate.py) | CLI evaluation harness comparing **Experiment 1 (no RAG)** vs. **Experiment 2 (with RAG)** on `response_test.jsonl` (supports `--synthetic` or local `--dataset` / `--curated-dir`). |
| [chat.py](../backend/app/schemas/chat.py) | Pydantic v2 contracts: `ChatRequest`, `ChatResponse`, `ChatSource`, `ChatSourcesResponse`, and `ChatHistoryRecord`. |
| [chat.py router](../backend/app/api/v1/chat.py) | FastAPI endpoints `POST /api/v1/chat` and `GET /api/v1/chat/{chat_id}/sources`. |

### Conversation Modes

`style.conversation_mode` in a personality file decides how replies sound:

| Mode | Used by | Behaviour |
| :--- | :--- | :--- |
| `companion` | `personas/mother.yaml`, `personas/sister.yaml` | Talks to the user in the persona's own spoken style, in first person. Small talk needs no memory. Citations are removed from the text; only memories the model cited are returned in `sources`. |
| `recall` | `personality.yaml` (default, evaluation) | Reports what was said, with inline citations, and abstains when nothing matches. |

- `style.speaks_as` says whose voice it is and to whom; `style.temperature` overrides `LLM_TEMPERATURE` in companion mode.
- `style.speech_habits` lists ways of speaking the model should copy in companion mode. `sister` uses it for "na" / "ண்ணா" (short for "anna"); `mother` uses it to be stricter and end replies with the user's name.
- `{user_name}` and `{user_name_tamil}` in a speech habit are filled from `USER_NAME` and `USER_NAME_TAMIL` (Tamil script) in `.env`, so real names stay out of Git. A habit that needs the name is dropped when it is empty.
- `local_fallback` and `use_rag=false` always use recall behaviour.
- Companion replies carry the flag `companion_mode`, plus `no_memory_used` and `grounded: false` when no memory was cited.
- Weak matches (below `CHAT_MIN_RETRIEVAL_CONFIDENCE`) only show the model how the persona talks and are never returned as sources.
- Identity questions, human/mother claims, and the AI-generated label work the same in both modes. The prompt also forbids inventing memories, but that part depends on the LLM, so check `sources` when a fact matters.

### Validation Behavior

The abstention and citation rules below describe recall mode.


- **Identity questions** ("Who are you?", "Are you my mother?", "நீ மனிதனா?") are answered first, without history, retrieval, or an LLM call. Ordinary questions that merely start alike ("Who are you going with?", "நீங்க airport-க்கு போனீங்களா?") go through RAG.
- **LLM skipped:** when no retrieved memory reaches `CHAT_MIN_RETRIEVAL_CONFIDENCE`, the reply is the abstention message and no LLM call is made.
- **Citations:** in `[conversation_id | segment_id]`, the segment must belong to that conversation in the retrieved evidence; otherwise the citation is removed (`stripped_invalid_citation`). This includes Kaggle batch IDs (`batch_conv_NNNN_seg_NNNN`). When one bracket holds several sources (`[conv | seg_1, conv | seg_2]`), every source is checked and one bad source removes the whole bracket.
- **Model abstention:** a reply that only says nothing was found returns `abstained: true`, `sources: []`, and the flag `llm_abstained`.
- **Human/mother claims** are blocked, including contractions ("I'm your mother"). Denials ("உணர்வுள்ள மனிதர் அல்ல") and verbatim quotes of retrieved turns are not.
- **Speakers and style (prompt only):** the model is told to name who said or did something, never retell it as its own action, skip greetings and self-introductions, use spoken Tamil, and keep Tamil words in Tamil script. The validator does not check these, so review real replies.
- **Busy LLM:** HTTP `429`, `502`, `503` and `504` are retried up to `LLM_MAX_RETRIES` times, waiting 1 s, then 2 s, or the server's `Retry-After`. If `Retry-After` is over 10 s, or retries run out, the API returns `503`. Timeouts are not retried.
- **Remote LLM payload:** the system blocks are sent as one system message, because many chat templates accept only one. `<think>` reasoning is removed from replies.
- **Voice:** `Phase3VoiceChatResponder` removes citation IDs from the spoken text; they stay in `sources`. An offline MongoDB/Qdrant returns `503`.

## API Endpoints

### `POST /api/v1/chat`
- **Request body (`ChatRequest`):**
  - `message` (`str`, required, 1–4000 chars, non-whitespace)
  - `session_id` (`str | None`, auto-generated if omitted)
  - `language` (`"auto" | "ta" | "en" | "ta-en"`, default `"auto"`)
  - `top_k` (`int | None`, 1–20, defaults to `CHAT_DEFAULT_TOP_K`)
  - `use_rag` (`bool`, default `true`; set `false` for Experiment 1 no-RAG mode)
  - `verified_only` (`bool`, default `false`)
  - `filters` (`SearchFilters | None`; `memory_type: "generated"` is rejected)
  - `include_observations` (`bool`, default `true`)
- **Response (`ChatResponse`):** `chat_id`, `session_id`, `message`, `reply`, `detected_language`, `used_rag`, `grounded`, `abstained`, `confidence`, `sources[]` (`conversation_id`, `segment_id`, `segment_ids`, timestamps, `speaker`, verbatim `snippet`, `memory_type`, `confidence`, `score`, `source_verified`), `validation_flags[]`, `provider`, `model`, `latency_ms`, `memory_type: "generated"`, `ai_generated: true`, `ai_generated_label: "AI-generated"`, `created_at`.
- **Error codes:** `400` (`filters.memory_type="generated"` or invalid `LLM_PROVIDER` / `VOICE_CHAT_RESPONDER`), `422` (blank/invalid payload), `503` (MongoDB/Qdrant unavailable or remote LLM endpoint missing URL/model/unreachable).

### `GET /api/v1/chat/{chat_id}/sources`
- Returns stored `ChatSourcesResponse` (`chat_id`, `session_id`, `reply`, `sources[]`, `validation_flags[]`, `memory_type: "generated"`, `ai_generated: true`, `ai_generated_label: "AI-generated"`, `created_at`).
- **Error codes:** `400` (invalid `chat_id` format), `404` (not found), `503` (MongoDB unavailable).

## Environment Variables & Defaults

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `auto` | `auto` \| `openai_compatible` \| `ollama` \| `colab_http` \| `local_fallback` (legacy `local_or_api` maps to `auto`). Explicit remote providers never silently fall back. |
| `LLM_MODEL` | `""` | Required for remote providers (e.g., `qwen2.5:7b`, Llama, or Gemma model ID). `local_fallback` reports `extractive-grounded-v1`. |
| `LLM_BASE_URL` | `""` | OpenAI-compatible base URL (hosted API, Colab tunnel, or Ollama default `http://127.0.0.1:11434/v1`). |
| `LLM_API_KEY` | `""` | Optional bearer token sent as `Authorization: Bearer ...` when set. |
| `LLM_TIMEOUT_SECONDS` | `60.0` | HTTP request timeout for remote LLM providers. |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature passed to remote providers. |
| `LLM_MAX_TOKENS` | `512` | Max completion tokens passed to remote providers. |
| `LLM_MAX_RETRIES` | `2` | Extra attempts after a temporary HTTP `429`/`502`/`503`/`504`; `0` disables retries. |
| `PERSONALITY_CONFIG_PATH` | `./backend/app/intelligence/personality.yaml` | Overrides the personality of `mother`. By default each persona uses its own file under `backend/app/intelligence/personas/` ([personas.md](personas.md)). A relative path not found in the current folder is resolved from the repository root. |
| `CHAT_DEFAULT_TOP_K` | `5` | Default Phase 2 retrieval window count per chat turn. |
| `CHAT_MAX_HISTORY_TURNS` | `6` | Maximum prior session turns included in prompt context. |
| `CHAT_MIN_RETRIEVAL_CONFIDENCE` | `0.25` | Below this top confidence, `response_validator.py` forces honest abstention. |
| `VOICE_CHAT_RESPONDER` | `placeholder` | Set to `phase3` to route `POST /api/v1/chat/voice` through `Phase3VoiceChatResponder` (`responder_mode: "phase3_rag_llm"`). |

## How to Run & Verify (PowerShell)

```powershell
# 1. Start MongoDB + Qdrant (127.0.0.1 only) and FastAPI backend
docker compose -f docker/docker-compose.yml up -d mongodb qdrant
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000

# 2. Send a grounded chat turn and inspect stored sources
$chat = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/chat" `
  -ContentType "application/json" `
  -Body '{"message":"When is the clinic checkup appointment?","language":"auto"}'
Invoke-RestMethod -Uri ("http://127.0.0.1:8000/api/v1/chat/" + $chat.chat_id + "/sources")

# 3. Run synthetic Experiment 1 (no RAG) vs. Experiment 2 (with RAG) baseline
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m app.intelligence.evaluate `
  --synthetic `
  --generate-dataset data/evaluation/response_test.jsonl `
  --exp1-out data/evaluation/experiment_1_no_rag.jsonl `
  --exp2-out data/evaluation/experiment_2_with_rag.jsonl `
  --report-out data/evaluation/chat_eval_report.json `
  --embedding-backend local_fallback `
  --provider local_fallback

# 4. Run Phase 3 tests
.\.venv\Scripts\python.exe -m pytest backend/tests/test_intelligence_engine.py backend/tests/test_chat_api.py backend/tests/test_chat_evaluation.py backend/tests/test_intelligence_regressions.py -v
```

To benchmark a live **Qwen**, **Llama**, or **Gemma** model on the same `response_test.jsonl`, pass `--provider openai_compatible --base-url <url> --model <model_id>` (or `--provider ollama --model <model_id>`).

## Safeguards & Exit Criteria Status
- **Always AI-generated:** MongoDB `chat_history` rejects any write whose `memory_type != "generated"` or `ai_generated == False`. Prior assistant turns are prefixed `[AI-generated prior turn]` inside prompts.
- **No silent remote fallback:** Explicit `openai_compatible`, `ollama`, and `colab_http` providers return HTTP `503` if unconfigured or unreachable. `auto` uses `local_fallback` only when `LLM_BASE_URL` is unset.
- **No personal data in config/docs:** `personality.yaml` stores baseline rules only; evidence-backed observations live in MongoDB `personality_observations`. Evaluation outputs under `data/evaluation/` remain gitignored.
- **Exit criteria (synthetic CPU baseline, 23 cases: 5 `ta`, 5 `en`, 5 `ta-en`, 5 `unanswerable`, 3 `identity`):**
  - Experiment 2 (`use_rag=true`) vs. Experiment 1 (`use_rag=false`): `grounded_rate` `1.0` vs. `0.0`, `citation_coverage` `1.0` vs. `0.0`, `expected_source_hit_rate` `1.0` vs. `0.0`, `abstention_accuracy` `1.0`, `identity_disclosure_rate` `1.0`, `ai_label_coverage` `1.0`.
  - Optional next step: evaluate hosted/Colab Qwen, Llama, or Gemma models on your local curated `response_test.jsonl`.
