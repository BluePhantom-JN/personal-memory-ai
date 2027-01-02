# MongoDB and the end-to-end request flow in Mother AI

Conventions: **[A]** = what this repository's code does, cited as `path:line` (repo root `d:/1/python/project-tree`, read 2027-01-01 at commit `608f24d`, branch `feat/chat-ui`). **[B]** = how the technology works, cited to official documentation. Nothing was run: no service was started, no query plan or timing was measured, and `.env`, `data/` and `models/` were not opened. Values marked "in use" come from repo memory docs, not from `.env`.

## Which services run, and how do they start and connect?

### Takeaway
[A] Docker Compose starts four containers: MongoDB, Qdrant, a FastAPI backend and an nginx/Angular frontend, all published on `127.0.0.1` only. An optional `share` profile adds a password proxy and a public Cloudflare tunnel. The LLM and the cloned-voice server are outside this stack.

### Cited Findings

**[A] Services** — source: `docker/docker-compose.yml`

| Service | Image / build | Host port → container | Volumes | Health check | Waits for |
|---|---|---|---|---|---|
| `mongodb` | `mongo:7` (:3) | `127.0.0.1:27017` → 27017 (:8) | named volume `mongo_data` → `/data/db` (:9-10) | `mongosh` ping, every 15 s, timeout 5 s, 5 retries (:11-15) | none |
| `qdrant` | `qdrant/qdrant:latest` (:18) | `127.0.0.1:6333` and `6334` (:23-24) | `qdrant_data` → `/qdrant/storage` (:26) | **none** | none |
| `backend` | built from `backend/` (:29) | `127.0.0.1:8000` → 8000 (:43) | `data` read-write, `data/raw` read-only, `models` read-only (:44-47) | HTTP GET `/`, 60 s start period (:48-54) | MongoDB *healthy*, Qdrant only *started* (:32-36) |
| `frontend` | built from `frontend/` (:57) | `127.0.0.1:4200` → 80 (:64) | none | none | backend healthy (:60-62) |
| `share` (profile) | `nginx:1.28-alpine` (:68) | none published | `share.conf` read-only (:78) | none | frontend (:72-73) |
| `tunnel` (profile) | `cloudflare/cloudflared:latest` (:89) | none published; makes an outbound tunnel to `http://share:80` (:95) | none | none | share |

- The four main services use `restart: unless-stopped`; the two `share` services use `restart: "no"` — `docker/docker-compose.yml:5,20,31,59,71,92`.
- `.env` is passed with `env_file`, then Compose overrides `MONGODB_URI=mongodb://mongodb:27017` and `QDRANT_URL=http://qdrant:6333`, because containers reach each other by service name — `docker/docker-compose.yml:37-41`.
- Backend image: `python:3.10-slim` plus `ffmpeg`, CPU-only `torch==2.14.1+cpu`, then `requirements-docker.txt`. It copies only `app/`; data, models and `.env` are never copied in — `backend/Dockerfile:1-21`. Uvicorn listens on `0.0.0.0:8000` *inside* the container (`:24`); the loopback limit comes from the Compose port mapping. The command sets no `--workers`.
- nginx serves the built Angular files and proxies `/api/` to `http://backend:8000`. It re-resolves the name every 5 s through Docker DNS (`127.0.0.11`), accepts bodies up to 30 MB, and waits 300 s for a response because the first question loads BGE-M3 — `frontend/nginx.conf:5-17`. Unknown paths fall back to `index.html` (`:19-22`).
- In development, `npm start` uses a proxy that sends `/api` to `http://127.0.0.1:8000` — `frontend/proxy.conf.json:2-4`, `frontend/angular.json:74-75`.
- The `share` proxy requires HTTP Basic auth, limits requests to 20/s with a burst of 60, and will not start without a user and password — `docker/share.conf:2,10-12`, `docker/docker-compose.yml:79-86`.

**[A] Backend start-up**
- At import, `main.py` loads settings, sets up logging, and validates the persona registry so a bad configuration fails at start rather than mid-chat — `backend/app/main.py:18-20`. It registers seven routers under `/api/v1` (`:70-76`) and maps typed errors to HTTP codes: unknown persona 404, LLM configuration 400, LLM unavailable 503, audio errors 400/413/415/503 (`:29-67`).
- There is no startup or lifespan hook that connects to MongoDB, creates indexes or loads the model — `backend/app/main.py` (whole file). Connections and models are created on first use.
- Settings come from environment variables or `.env` through `pydantic-settings`, cached with `lru_cache`, so a change needs a restart — `backend/app/core/config.py:9-14,99-101`. Database defaults: `mongodb://127.0.0.1:27017`, `mother_ai`, server selection timeout 2000 ms, Qdrant timeout 5 s — `config.py:30-35`.
- `GET /api/v1/health` pings MongoDB (1.5 s limit) with a **new, temporary `MongoClient` per call**, and calls Qdrant's `/healthz`; it returns `ok` or `degraded` — `backend/app/api/v1/health.py:13-47`. The UI calls it when the chat screen opens and on retry, and names the service that is down — `frontend/src/app/chat/chat.ts` (`checkHealth`).

**[A] Dependency injection and caches** — `backend/app/api/deps.py`
- `get_request_persona` reads `persona_id` from the query string and the JSON/form body. Two different values give 400; none gives the default persona; an unknown one gives 404 (`:42-74`).
- One `MemoryManager` is cached per persona, all sharing **one** embedder; a process-wide `RLock` stops two first requests from building them twice (`:35-39,77-93`).
- LLM clients are cached by a key of provider, model, URL, key, timeout, temperature and max tokens. The offline fallback client is not cached because it carries one persona's personality (`:118-139`).
- `ChatService` is built per request, which re-reads the personality YAML each time (`:142-151`, `backend/app/intelligence/chat_service.py:328-351`).

### Inferences
- The backend's health check calls `/`, which touches no database (`main.py:79-85`), so "healthy" means only that the web server answers. Use `/api/v1/health` to check databases.
- Because Qdrant has no health check and is only required to be *started*, an early search could get a 503 while Qdrant boots.
- `mongo:7` and especially `:latest` are moving tags, so a later pull can change versions.

### Gaps
- The exact MongoDB 7.x patch and Qdrant version now in the local containers are unknown (Docker was not queried; the Docker Hub text retrieved did not state what tag `7` points to).

## How does this project use MongoDB?

### Takeaway
[A] MongoDB 7 is the source of truth: it holds every turn's full text and metadata, plus the chat history. Each persona has its own database with the same five collections. Loads are idempotent upserts keyed on application IDs backed by unique indexes, but they never delete old records.

### Cited Findings

**[A] Version and driver**
- Server image `mongo:7` — `docker/docker-compose.yml:3`. Driver requirement `pymongo>=4.10.0,<5.0.0` — `backend/requirements-core.txt`; the local `.venv` has **4.18.3** (read from package metadata). The container's version may differ, because the requirement is a range.
- The synchronous `MongoClient` is used, with only `serverSelectionTimeoutMS` set (2000 ms) — `backend/app/database/mongodb.py:143-155`. No pool size, write concern, TLS or credentials are set in code, and Compose configures no MongoDB user — `docker/docker-compose.yml:2-15`.
- `MongoStore` is a protocol with two implementations: `PyMongoStore` (live) and `InMemoryMongoStore` (dicts and an `RLock`, for tests and dry runs). `create_mongo_store` picks the second only for the URI `memory://`, so a dead server never silently falls back — `mongodb.py:54-137,140,428-437,681-693`.

**[A] One database per persona**
- `mother` → `mother_ai`; `sister` → `sister_ai` — `backend/app/core/personas.yaml:13,32`.
- The registry refuses two personas that share a database, Qdrant collection, curated folder or voice folder — `backend/app/core/personas.py:19-25,94-104`. Older single-persona `.env` settings apply to `mother` only, and only when changed from their defaults (`:135-149`).
- All collection names are fixed in `PyMongoStore.__init__` — `mongodb.py:156-161`.

**[A] Collections and fields** (contracts in `backend/app/schemas/`)

| Collection | One document is | Fields | Contract |
|---|---|---|---|
| `conversations` | one call or one WhatsApp chat | `conversation_id`, `source_file`, `source_type`, `language`, `date`, `speakers[]`, `message_count`, `verified`, `memory_type`, `topic`, `metadata` | `memory.py:43-63` |
| `segments` | one turn or message | `segment_id`, `conversation_id`, `turn_index`, `source_file`, `source_type`, `speaker`, `start`, `end`, `date`, `time`, `text_original`, `text_normalized`, `translation_en`, `language`, `verified`, `memory_type`, `overlapping` | `memory.py:66-100` (also requires `end > start`) |
| `memories` | one hand-written fact | `memory_id`, `category`, `description`, `people[]`, `source_conversation`, `source_segments[]`, `memory_type`, `confidence`, `language`, `date` | `memory.py:103-122` |
| `personality_observations` | one speech pattern with evidence | `observation_id`, `pattern`, `category`, `description`, `evidence_conversations[]`, `evidence_segments[]`, `language`, `confidence` | `memory.py:125-137` |
| `chat_history` | one user message **and** its AI reply | `chat_id`, `persona_id`, `session_id`, `user_message`, `assistant_reply`, `detected_language`, `used_rag`, `grounded`, `abstained`, `confidence`, `sources[]` (embedded), `validation_flags[]`, `provider`, `model`, `latency_ms`, `memory_type`, `ai_generated`, `ai_generated_label`, `created_at` | `chat.py:123-146` |

- Models are serialised with `model_dump(mode="json")` — `mongodb.py:19-20`. So enums and `created_at` are stored as strings; `created_at` is a UTC ISO-8601 string (`chat_service.py:36-37`), not a BSON date.
- `_id` is removed before writing and hidden on reads (`{"_id": 0}`) — `mongodb.py:27,301,310`. The app's own IDs are the working keys.
- Size on 31 Dec 2026 per repo notes: `mother` 16,475 turns in 626 conversations; `sister` 90,376 call turns plus 5,316 WhatsApp turns in 310 conversations. Neither persona has a hand-written `memories.jsonl` — `memory/handoff.md` (State table).

**[A] Every index** — `mongodb.py:163-192`

| Collection | Index | Purpose or status in current code |
|---|---|---|
| `conversations` | `conversation_id` **unique** | upsert key, detail lookup, list sort |
| | `source_type`; `language`; `verified` | optional filters in `GET /conversations` |
| | `speakers` | same; multikey, since the field is an array |
| `segments` | `segment_id` **unique** | upsert key and the `$in` fetch in every search |
| | `conversation_id, turn_index` (compound) | all turns of one conversation, in order |
| | `speaker`; `verified`; `language` | **no current query filters on `speaker` or `language`**; `verified` is only an extra condition beside an ID filter |
| `memories` | `memory_id` **unique** | upsert key |
| | `memory_type`; `category` | filters of `list_memories`, which no application code calls |
| | `source_conversation` | no current query uses it |
| `personality_observations` | `observation_id` **unique** | upsert key and list sort |
| | `category` | no current query uses it |
| `chat_history` | `chat_id` **unique** | upsert key; source lookup |
| | `session_id, created_at` (compound) | recent turns of a session |
| | `memory_type` | no current query uses it |

- With the automatic `_id` index, that is 6 + 6 + 5 + 3 + 4 = 24 indexes per persona database.
- `ensure_indexes()` is called in one application place, `MemoryManager.ingest_dataset` — `backend/app/memory/memory_manager.py:264`. The API never calls it.

**[A] Writes and idempotency**
- Loads use `ReplaceOne({key: id}, doc, upsert=True)` in batches of 1000 through `bulk_write(..., ordered=False)` — `mongodb.py:194-223`. Loading the same file twice therefore replaces documents instead of duplicating them. A test re-upserts four records and expects counts of 1 (`backend/tests/test_database.py`, against the in-memory store).
- Replacement is whole-document: a field missing from the new record becomes its default. There is no partial `$set`.
- **Old records are never deleted.** If a new export drops a turn, the old one stays. `docs/personas.md:115-118` warns that a new batch can reuse IDs for different calls and gives a manual `deleteMany`.
- Chat turns are saved with `replace_one(..., upsert=True)` on a random `chat_id` — `mongodb.py:386-391`; IDs are `chat_` + 16 hex and `sess_` + 12 hex characters — `chat_service.py:77-78`.
- A guard rejects any `chat_history` record that is not `memory_type="generated"` or has `ai_generated=False`, then forces both values and the label — `mongodb.py:38-51`.
- MongoDB's own schema validation is not used; checks live in Pydantic and in `_serialize_record` — `mongodb.py:17-35`.

**[A] Concurrency**
- Each `PyMongoStore` creates its own `MongoClient`, so a backend that has served both personas holds two clients (`memory_manager.py:130-134`, cached in `deps.py:81-92`).
- No application lock surrounds live MongoDB calls; locks exist only around the caches (`deps.py:36`), the BGE-M3 load (`embeddings.py`, `BGEM3Embedder._load_model`), the Tanglish word list (`memory_manager.py:78,100-104`), and the in-memory store.
- `test_concurrency_regression.py:13-149` covers the *in-memory* store with 6-8 threads, not live MongoDB.
- No multi-document transactions are used, and there is no transaction across MongoDB and Qdrant.

**[A] Chat session storage**
- A session is only a shared `session_id`; there is no sessions collection. The history read takes the newest 6 records, then reverses them to oldest-first — `mongodb.py:396-408`; limit from `config.py:95`.
- `GET /api/v1/chat/{chat_id}/sources` returns the stored sources for one reply — `backend/app/api/v1/chat.py:72-97`. **No endpoint lists sessions or past chat messages.** `GET /api/v1/conversations` lists *recorded* conversations, not AI chats — `conversations.py:31-83`.
- The browser keeps the visible thread and `session_id` per persona in `sessionStorage`; it survives a reload and is dropped when the tab closes — `frontend/src/app/core/conversation.ts:50-58,218-229`. "New conversation" clears the browser copy only; MongoDB keeps the old turns (`conversation.ts:151-156`).
- `chat_history` has no expiry (no TTL index) and no delete endpoint — `mongodb.py:188-192`; `chat.py`.

**[A] What MongoDB holds that Qdrant does not**

| Only in MongoDB | In both | Only in Qdrant |
|---|---|---|
| Individual turns as records: per-turn speaker, times, `verified`, `turn_index`, `overlapping`, `text_normalized`, `translation_en` | Text (Qdrant keeps a joined `speaker: text` copy per chunk in its payload) | Dense and sparse vectors |
| `source_file`, `message_count`, `metadata` | `conversation_id`, `segment_ids`, speakers, language, dates, `memory_type` | Chunk grouping (`chunk_id`, 3-8 turn windows, `turn_count`) |
| `personality_observations`, `chat_history` | Hand-written memories | RRF ranking |

  Sources: payload `backend/app/database/qdrant.py:225-247` (chunks) and `:306-329` (memories); schemas above.
- Generated text cannot enter the index: upserts raise an error for `generated` items (`qdrant.py:212-215,293-296`) and every search excludes that type (`:351-356`).

### Inferences
- **`chat_history` indexes depend on a load having run.** If someone chats with a persona whose data was never loaded, MongoDB creates the collection on first write without the unique or session index until the loader runs. Both personas are loaded, so this affects only new databases.
- **Two reads probably need an in-memory sort.** Chat history sorts by `created_at, chat_id`, and segments by `turn_index, segment_id`, but the last field of each sort is not in the compound index. Under the documented index-sort rules (see the internals section) the index finds the matching documents but does not supply the full order. The sets are small (one session, one conversation), so the cost should be minor. Not confirmed with `explain()`.
- Several single-field indexes add write work with no reader today. With about 112,000 turns in total this is an observation, not a proven problem.
- MongoDB is needed at query time, not only for storage: without it, search cannot return per-turn evidence and the chat fails with 503.
- Since MongoDB holds every turn, Qdrant can be rebuilt from it (`index_conversation` can read turns back, `memory_manager.py:177-190`), although the provided loader rebuilds from the JSONL files. `chat_history` exists only in MongoDB, so losing `mongo_data` loses it for good.

### Gaps
- Actual index usage, collection sizes and disk use were not measured.
- No backup procedure for the `mongo_data` volume was found in the files read.

## What happens, step by step, on a typed `POST /api/v1/chat`?

### Takeaway
[A] The request resolves a persona, answers identity questions directly, reads recent history from MongoDB, searches Qdrant and then fetches full turns from MongoDB, builds a prompt, calls the LLM, validates the reply and saves the turn. In companion mode, which both personas use, the LLM is called even when nothing relevant was found.

### Cited Findings

**[A] The trace**

1. **Browser.** `ChatApi.send` posts `persona_id`, `message`, `language` and `session_id` (null on the first turn) — `frontend/src/app/core/chat-api.ts:84-96` (`send`). nginx forwards `/api/`.
2. **Dependencies.** Persona → scoped settings → cached `MemoryManager` → LLM client → `ChatService` — `deps.py:60-151`. Handlers and these dependencies are plain `def` functions except the persona resolver.
3. **Validation.** `ChatRequest`: message 1-4000 characters and not blank, `session_id` up to 128 characters, `top_k` 1-20, `use_rag` true, `verified_only` false, `include_observations` true by default — `schemas/chat.py:41-75`. Asking for `memory_type=generated` returns 400 — `api/v1/chat.py:42-46`.
4. **IDs and language.** New `chat_id`; new `session_id` if none; UTC `created_at`. Language is the user's choice, or detected by script: Tamil and Latin letters → `ta-en`, Tamil → `ta`, Latin → `en` — `chat_service.py:77-80`, `personality.py:152-161`, `ingestion/text_processor.py:39-49`. So Tamil typed in Latin letters is detected as `en`; the persona prompt tells the model to answer that in Tamil script (`personas/mother.yaml:20-22`).
5. **Identity shortcut.** Regex patterns match questions such as "who are you?" or "are you my mother?" in English and Tamil. The reply is a fixed AI-identity notice, with flag `identity_disclosure`. No history, search or LLM call; the turn is saved — `chat_service.py:95-144`, `personality.py:164-196`.
6. **History.** MongoDB returns the last 6 turns of the session — `chat_service.py:146-153`.
7. **Search** (if `use_rag`) — `chat_service.py:155-167`, `memory/retrieval.py:169-402`. Hand-off summary only:
   - The query is cleaned and NFC-normalised (`:29-35`). Tanglish is converted to Tamil script with a word list built from this persona's own MongoDB turns on first use (`memory_manager.py:93-104`; full scan of `text_original` in `mongodb.py:339-342`).
   - BGE-M3 makes dense and sparse vectors **locally**. Qdrant fetches 20 candidates per vector and fuses them with RRF to the top 5 — `qdrant.py:449-472`, `config.py:47-48`.
   - Hits weak on *both* signals (dense < 0.25 and sparse < 0.15) are dropped. `relevant` is true if any hit reaches the relevance cutoffs (0.54 dense or 0.27 sparse in `.env.example:48-49`; code defaults are 0, which turns the check off) — `retrieval.py:234-277`.
   - **MongoDB step:** all segment IDs of the surviving hits are fetched in one `$in` query and placed back in chunk order — `retrieval.py:291-317`, `mongodb.py:324-337`. IDs missing in MongoDB are silently skipped.
   - Confidence = base × (0.5 + 0.5 × signal), with base 1.0 verified, 0.75 derived, 0.5 uncertain — `retrieval.py:100-107,353-364`.
8. **Observations.** Up to 10 `personality_observations` are read — `chat_service.py:169-174`.
9. **Mode choice.** Companion mode needs all three: personality says `companion`, `use_rag` is true, and the provider is not `local_fallback`. Otherwise recall mode — `chat_service.py:176-182`. Both persona files say `companion` with temperature 0.7 (`personas/mother.yaml:30,42`, `sister.yaml:30,38`).
10. **Relevance branch** — `chat_service.py:183-191`. Recall mode discards all results if the search was not relevant. Companion mode **keeps weak results**, but only as examples of how the persona talks.
11. **Prompt** — `prompt_builder.py:200-264`. Three system blocks (rules; personality and observations; memories), then history, then the user's message. Memory lines carry conversation ID, segment ID, time, speaker, type, confidence and up to 400 characters of the turn (`:125-172,210`). Earlier AI replies are tagged `[AI-generated prior turn]` (`:175-197`). In companion mode a reminder block follows the memories, and weak results get a note saying never to use them as facts (`:236-242`).
12. **LLM call or skip** — `chat_service.py:207-233`. In recall mode with no eligible memory the LLM is skipped. Otherwise the client posts to `<LLM_BASE_URL>/chat/completions` with the system blocks merged into one — `llm.py:87-93,114-122,161-206`. Defaults: 60 s timeout, 512 max tokens. HTTP 429/502/503/504 are retried up to 2 times, waiting 1 s then 2 s or the server's `Retry-After`; a wait over 10 s stops the retries (`:29-30,96-102,199-206`). `<think>` text is removed (`:105-111`).
13. **Validation** — `response_validator.py`; see the table below.
14. **Save, then answer.** The turn, including source snippets, is written to `chat_history`, then returned — `chat_service.py:254-299`. The browser stores the returned `session_id` for the next turn (`conversation.ts:158-174`).

**[A] Companion versus recall**

| | Companion (both personas) | Recall (evaluation, `local_fallback`, `use_rag=false`) |
|---|---|---|
| Voice | First person, as the persona, 1-3 short sentences | Reports what was said (`prompt_builder.py:35-72` vs `:86-122`) |
| Nothing relevant found | LLM still called; weak matches are style examples | Results dropped, LLM skipped, fixed "could not find" reply |
| Citations | Removed from the text; only cited memories become `sources` (`response_validator.py:281-344`) | Stay inline; invalid ones removed; all retrieved results become `sources` (`:449-456,480-525`) |
| No citation | Allowed: `grounded=false`, flag `no_memory_used` (`:334-343`) | Allowed; marked abstained if the text only says nothing was found (`:505-515`) |
| Both | Empty reply → abstention message; claims to be human, conscious or the real relative → identity notice (`:311-320,434-447`) | same |

- Companion mode also replaces a reply containing listed phrases such as "I remember when we" with the abstention message, when no memory was cited (`:66-77,328-333`).
- With `use_rag=false`, the LLM is still called and the reply is marked `grounded=false` (`:458-478`).

**[A] Failure behaviour**

| Failure | Result | Saved? |
|---|---|---|
| Invalid body | 422 | no |
| Unknown persona / two different personas | 404 / 400 | no |
| MongoDB or Qdrant unreachable | 503 "Memory store unavailable" (`api/v1/chat.py:65-69`) | no |
| Bad `LLM_PROVIDER` | 400 | no |
| LLM URL or model missing, unreachable, timed out, or retries exhausted | 503 (`llm.py:171-178,207-217`) | no |
| `LLM_PROVIDER=auto` with no base URL | `local_fallback` quotes up to two memory lines without an LLM (`llm.py:356-387,433-446`) | yes |
| Explicit remote provider fails | **No** silent fallback (`llm.py:413-415`) | no |
| Qdrant collection missing | Empty result, not an error (`qdrant.py:446-447`) | yes |

- The UI attaches the error to the message and offers a retry — `conversation.ts:107-112,176-179`.

**[A] What leaves the computer**
- MongoDB, Qdrant and BGE-M3 run locally. The LLM call goes to whatever `LLM_BASE_URL` names; repo notes say hosted Gemini is in use (`memory/project-summary.md`, settings table).
- The payload contains the user's message, up to 6 earlier exchanges, the retrieved transcript turns with IDs, speaker labels and dates, personality text, observations, and speech habits, which can include `USER_NAME` — `prompt_builder.py:149-172,183-197`, `personality.py:142-148`.
- Not sent: audio, vectors, or the rest of the database. An identity question sends nothing.
- With `LLM_PROVIDER=ollama` on the default URL (`http://127.0.0.1:11434/v1`), chat text stays local — `llm.py:28,448-459`. From inside the backend container, `127.0.0.1` is the container itself, so that default would not reach Ollama on the host.
- The `share` profile exposes the UI through Cloudflare, behind a password — `docker/docker-compose.yml:66-95`.

**[A] Voice hand-off.** `POST /chat/voice` runs speech-to-text, then (if `VOICE_CHAT_RESPONDER=phase3`) this same `ChatService.chat`, then text-to-speech — `api/v1/voice.py:345-440`, `chat_service.py:354-390`. No `session_id` is passed, so each voice turn starts a new session without history (`deps.py:189-192`). It uses the same databases and saves to `chat_history`.

**[B]** FastAPI runs a path function or dependency declared with plain `def` in an external threadpool, so blocking calls do not block the server's event loop — [FastAPI: async](https://fastapi.tiangolo.com/async/).

### Inferences
- **In companion mode, transcript text goes to the hosted LLM even for small talk.** Weak, unrelated matches are included as style examples (steps 10-12). The upper bound is 5 chunks × 8 turns × 400 characters. This is wider than the project summary's "matching transcript parts".
- **`CHAT_MIN_RETRIEVAL_CONFIDENCE=0.25` almost never rejects anything.** The formula gives at least 0.5 for verified, 0.375 for derived and 0.25 for uncertain chunks, and the test is "less than 0.25". Only a hand-written memory with a lower recorded confidence could fail. The relevance cutoffs do the real filtering, so leaving them at 0 effectively removes it.
- If the LLM succeeds but the final MongoDB save fails, the user gets a 503 and the reply is lost.
- Two simultaneous messages in one session can each miss the other in their history, because history is read at the start and written at the end. The UI prevents this for one tab by disabling send while waiting (`chat.ts`, `busy`/`canSend`).
- `created_at` is the request's start time, not when the reply finished.
- An unexpected error outside the listed types, for example a missing model file, would surface as a generic 500.

### Gaps
- Step timings were not measured here. Repo notes (31 Dec 2026) report about 0.75 s per search for `mother`, 0.92 s median for a Tanglish search for `sister`, and about 27 s for the first search while the model loads — `memory/handoff.md`.
- Whether the live `.env` matches `.env.example` was not checked, by instruction.

## How does data get from curated files into MongoDB and Qdrant?

### Takeaway
[A] An exporter turns reviewed transcripts into JSONL; a loader CLI validates them, writes everything to MongoDB first, then chunks, embeds and indexes each conversation into Qdrant. It can be re-run safely, but it is not atomic across the two stores.

### Cited Findings

**[A] 1. Curated files**
- Calls: `transcript_exporter` keeps only turns that are verified, not rejected, have text and have a speaker, and writes `conversations.jsonl` and `speaker_segments.jsonl` — `backend/app/ingestion/transcript_exporter.py:77-86,108-185,211-219`. `turn_index` counts skipped turns too, so gaps stay visible (`:135-136`). It refuses clashing conversation IDs and duplicate segment IDs (`:117-125`).
- WhatsApp: `text_processor` parses `.txt` exports into `whatsapp_conversations.jsonl` and `whatsapp_segments.jsonl`, and marks every message `verified: True` — `backend/app/ingestion/text_processor.py` (`parse_whatsapp_file`, `main`).

**[A] 2. Loader** — `python -m app.memory.loader --persona <id>`; `backend/app/memory/loader.py`
- Reads up to six files and skips missing ones: two conversation files, two segment files, `memories.jsonl`, `personality_observations.jsonl` (`:18-21,116-121`).
- Removes duplicate IDs, keeping the last (`:24-37`); stops if one conversation ID comes from two source files (`:40-49`); fills missing `turn_index` values (`:140-166`); builds a conversation record when only turns exist (`:67-91,168-172`).
- Refuses flags that point at another persona's folder, database or collection (`:243-251`). Prints counts only, never text (`:276-277`).

**[A] 3. `MemoryManager.ingest_dataset`** — `memory_manager.py:254-331`

| Order | Action |
|---|---|
| 1 | Create MongoDB indexes; create the Qdrant collection if missing (`:264-265`) |
| 2 | Validate every record with Pydantic; one bad record stops the load before any data is written (`:267-281`) |
| 3 | Upsert to MongoDB: conversations, segments, memories, observations (`:283-295`) |
| 4 | For each conversation: delete its old chunks in Qdrant, re-chunk, embed, upsert (`:313-319`, `:166-215`) |
| 5 | Embed and index hand-written memories (`:322`) |

- Chunks are windows of 3-8 turns with 2 turns of overlap, split at date changes or gaps over 300 s, and kept so a question stays with its answer — `memory/chunking.py:186-298`; sizes in `config.py:44-46`. A chunk with any unverified turn becomes `uncertain` (`:101-102,160`).
- Point IDs are UUIDv5 values derived from the chunk ID, so the same chunk always gets the same ID — `qdrant.py:104-110`. Upserts go in batches of 64 (`:192`).
- `--recreate-collection` drops the **Qdrant** collection only; MongoDB is not cleared — `loader.py:188,220-224`. The drop happens *before* record validation (`loader.py:188-189`), so a bad record can leave the persona with an empty collection until a load succeeds.
- BGE-M3 on this CPU takes about 0.4 s per passage, so 17,000 passages take about 2 hours — `docs/phase-2-memory-rag.md:72`.

### Inferences
- MongoDB fills in the first part of a load; Qdrant fills over hours. During that time new turns can be listed but are not all searchable, and an interruption leaves Qdrant behind. Running the loader again repairs it.
- A turn removed from the files stays in MongoDB, while the chunks of re-loaded conversations are rebuilt without it. A whole conversation removed from the files stays in both stores unless deleted by hand (or, for Qdrant, with `--recreate-collection`).
- The loader is a separate process, so a running backend keeps its old Tanglish word list; the docs say to restart it (`docs/phase-2-memory-rag.md:46`).

### Gaps
- Interrupted-load recovery was reasoned from code, not tested.

## How does MongoDB 7 work internally, where it matters here?

### Takeaway
[B] MongoDB stores BSON documents in WiredTiger, which keeps data and indexes in B-trees, gives each operation a consistent snapshot, controls writes per document, and combines a write-ahead journal with 60-second checkpoints to survive crashes. This project runs it as one standalone server, which changes journaling, write acknowledgement and retries.

### Cited Findings

**[B] BSON**
- Documents are stored as BSON, a binary form of JSON with more types; the maximum size is 16 MiB; fields are ordered and `_id` is always first — [Documents](https://www.mongodb.com/docs/v7.0/core/document/).
- If `_id` is missing, the driver generates an ObjectId — [Documents](https://www.mongodb.com/docs/v7.0/core/document/).
- A document starts with an int32 total length, followed by typed elements (type byte, field name, value), and ends with a zero byte. Values are little-endian; strings carry a byte length; arrays are documents with keys "0", "1", and so on; a date is an int64 of UTC milliseconds — [BSON spec](https://bsonspec.org/spec.html).

**[B] B-tree storage**
- Root and internal pages hold keys and references; leaf pages hold keys and values. Pages have separate in-memory and on-disk forms; updates are chained into an update list, and pages split at a size limit — [WiredTiger: B-Trees](https://source.wiredtiger.com/11.2.0/arch-btree.html).
- *Reconciliation* turns an in-memory page into on-disk pages. WiredTiger's own defaults: 5 MB maximum in memory, 32 KB leaf pages, 4 KB internal pages — [WiredTiger: page size and compression](https://source.wiredtiger.com/11.2.0/tune_page_size_and_comp.html). These are library defaults; MongoDB may set others.

**[B] Cache**
- Default cache size is the larger of 50% of (RAM − 1 GB) or 0.256 GB; the remaining free memory serves the operating system's file cache — [WiredTiger in MongoDB 7.0](https://www.mongodb.com/docs/v7.0/core/wiredtiger/).
- Collection data is uncompressed in the WiredTiger cache; index entries keep prefix compression there; the file cache holds the on-disk (compressed) form — [same page](https://www.mongodb.com/docs/v7.0/core/wiredtiger/).
- Eviction keeps the cache near its target. Dirty pages are reconciled: the newest value goes to the data store and older values to the *history store*. At the trigger level, application threads must help evict — [WiredTiger: Eviction](https://source.wiredtiger.com/11.2.0/arch-eviction.html).

**[B] Snapshots and concurrency**
- A snapshot records a range of transaction IDs plus those still running. Changes from later or still-running transactions are invisible to it, and a transaction always sees its own writes — [WiredTiger: Snapshot](https://source.wiredtiger.com/11.2.0/arch-snapshot.html).
- Writes use document-level concurrency control, so clients can change different documents of one collection at the same time — [WiredTiger in MongoDB 7.0](https://www.mongodb.com/docs/v7.0/core/wiredtiger/).
- A write to one document is atomic. An operation touching many documents is not atomic as a whole, and other operations can interleave — [Atomicity](https://www.mongodb.com/docs/v7.0/core/write-operations-atomicity/).

**[B] Journal and checkpoints**
- A checkpoint is a point from which WiredTiger can recover — [WiredTiger: Checkpoint](https://source.wiredtiger.com/11.2.0/arch-checkpoint.html). MongoDB creates one every 60 seconds — [WiredTiger in MongoDB 7.0](https://www.mongodb.com/docs/v7.0/core/wiredtiger/).
- The journal is a write-ahead log and has been always on since 6.1. It is synced to disk every 100 ms, on `j: true` writes, and when a new journal file starts (about every 100 MB). Buffered records can be lost in a hard shutdown — [Journaling](https://www.mongodb.com/docs/v7.0/core/journaling/).
- **Standalone servers journal all collections and have no oplog.** Recovery loads the last checkpoint, then replays the journal — [Journaling](https://www.mongodb.com/docs/v7.0/core/journaling/).
- The implicit default write concern is `w: "majority"`. On a standalone, that is acknowledged after the on-disk journal write, while `w: 1` is acknowledged from memory — [Write concern](https://www.mongodb.com/docs/v7.0/reference/write-concern/).

**[B] Compression**
- Defaults: snappy block compression for most collections, prefix compression for all indexes, snappy for the journal (records of 128 bytes or less stay uncompressed) — [WiredTiger in MongoDB 7.0](https://www.mongodb.com/docs/v7.0/core/wiredtiger/).

**[B] Indexes**
- Indexes are B-trees ordered by field value, which supports equality and range queries; each insert must also update every index — [Indexes](https://www.mongodb.com/docs/v7.0/indexes/).
- An index on an array field automatically becomes *multikey* — [Multikey indexes](https://www.mongodb.com/docs/v7.0/core/indexes/index-types/index-multikey/).
- A compound index can supply a sort when the query has equality conditions on the earlier keys and the sort fields follow in index order, all in the same or all in the reverse direction. Otherwise MongoDB sorts in memory, spilling to disk above 100 MB by default — [Sort with indexes](https://www.mongodb.com/docs/v7.0/tutorial/sort-results-with-indexes/).

**[B] Upserts and bulk writes**
- `replaceOne` with `upsert: true` replaces the match or inserts a new document; the filter fields should be uniquely indexed to avoid multiple upserts — [replaceOne](https://www.mongodb.com/docs/v7.0/reference/method/db.collection.replaceOne/).
- Without a unique index, simultaneous upserts can create duplicates. With one, exactly one inserts; the others update that document or fail with a unique-key collision. Updating needs, among other conditions, an equality match on the indexed field — [update: upsert with duplicate values](https://www.mongodb.com/docs/v7.0/reference/method/db.collection.update/).
- With `ordered: false`, operations may run in parallel, and all operations without errors complete even if some fail — [bulkWrite](https://www.mongodb.com/docs/v7.0/reference/method/db.collection.bulkWrite/).

**[B] Driver**
- `MongoClient` is thread-safe with built-in pooling. Its constructor returns at once and connects in background threads. Defaults: pool 0-100 connections, server selection 30 s, connect 20 s, no socket timeout — [PyMongo MongoClient](https://pymongo.readthedocs.io/en/stable/api/pymongo/mongo_client.html).
- A pool caches open connections; at the maximum, further requests wait — [PyMongo connection pools](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/connect/connection-options/connection-pools/).
- Each client has its own pool; the guidance is one client per application, unless it connects to many clusters — [Connection pool overview](https://www.mongodb.com/docs/manual/administration/connection-pool-overview/).
- Retryable writes need a replica set or sharded cluster and are **not supported on standalone servers** — [Retryable writes](https://www.mongodb.com/docs/v7.0/core/retryable-writes/).

**[B] Security and support**
- `security.authorization` is disabled by default, which lets any user reach any database — [Configuration options](https://www.mongodb.com/docs/v7.0/reference/configuration-options/). The Docker image also needs no login by default — [Docker Hub: mongo](https://hub.docker.com/_/mongo).
- MongoDB 7.0 reaches end of life on 31 August 2027 — [Lifecycle schedules](https://www.mongodb.com/legal/support-policy/lifecycles).

### Inferences (B applied to A)
- **One indexed fetch per search.** Up to 5 chunks × 8 turns means at most about 40 point lookups on the unique `segment_id` index.
- **Safe repeated loads.** The filter is a single equality on a uniquely indexed field and each replacement is atomic, so two loaders cannot create duplicates; the last writer wins. A failed batch keeps its other writes, and a re-run fills the gaps.
- **Not atomic overall.** A load is many separate atomic writes across four collections and then a second database. Readers can see it half done.
- **Durability of a chat turn.** The code sets no write concern, so the implicit default applies. Read literally, the documentation says a standalone then acknowledges after the journal reaches disk. This was not tested; the cautious claim is that at most about 100 ms of writes is at risk in a hard crash.
- **A dropped connection is not retried** for writes, since the server is a standalone; the user sees a 503.
- **Fast failure.** The 2 s server selection limit replaces PyMongo's 30 s default, so a stopped MongoDB gives an error in about 2 s. There is no socket timeout, so a hung server could block longer.
- **Two pools are harmless here**, though one client could serve both databases: `PyMongoStore` already accepts a shared `client` (`mongodb.py:147`). The health endpoint's client per call goes against the pooling advice but is rarely called.
- **Cache size on this laptop.** Compose sets no memory limit. If Docker Desktop uses WSL 2 with defaults, its VM gets 50% of Windows memory ([WSL settings](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)), about 8 GB of 16 GB, so the default cache would be about 3.5 GB. That is a ceiling, not a reservation, but it shares the VM with Qdrant and BGE-M3. The actual setup was not checked.
- **Access control is the loopback binding only.** Any program on this computer, or container on the Compose network, can read both databases without a password.

### Gaps
- The WiredTiger pages cited are for release 11.2.0, and the guide says it is not updated in step with the code. The exact WiredTiger version inside this `mongo:7` image was not confirmed.
- The official text on cache sizing inside memory-limited containers could not be retrieved. It does not apply now, because no limit is set.

## Where do the repo's docs and the code disagree?

### Takeaway
[A] The docs are mostly accurate. The mismatches below matter because the final document should follow the code.

### Cited Findings

| Doc says | Code does |
|---|---|
| Phase 2 diagram: MongoDB → chunking (`docs/phase-2-memory-rag.md:12-15`) | The loader chunks the records it already holds in memory; it reads back from MongoDB only when no segments are passed (`memory_manager.py:186-190,313-319`) |
| Weak matches are those below `CHAT_MIN_RETRIEVAL_CONFIDENCE`; the LLM is skipped below it (`docs/phase-3-llm-personality.md:59,68`) | The search's `relevant` flag is checked too, and is the check that matters in practice (`chat_service.py:183-191,211-213`) |
| Phase 3 diagram: "no memory above min confidence: skip LLM" (`:23`) | True in recall mode only; companion mode calls the LLM (`chat_service.py:211`) |
| Runtime flow: "verified mother turns are fetched", and the AI "explicitly states" when nothing matches (`docs/README.md:72,75`) | `verified_only` is false by default and all speakers' turns are fetched (`schemas/chat.py:52`, `retrieval.py:291-306`); the explicit statement is enforced in recall mode, while companion mode relies on the prompt |
| Search response fields (`README.md:220`) | Also returns `converted_query` and `relevant` (`schemas/memory.py:283-286`) |
| Hosted LLM gets "matching transcript parts" (`memory/project-summary.md`) | In companion mode, non-matching parts too (`chat_service.py:183-185`) |
| "All services bind to `127.0.0.1`" (`memory/project-summary.md`) | True for published ports; inside its container the backend listens on `0.0.0.0` (`backend/Dockerfile:24`), and the optional `share` profile is public by design |
| `segments` field list (`docs/phase-2-memory-rag.md:30`) | Omits `turn_index`, `source_file`, `source_type`, `date`, `time`, `memory_type`, `overlapping` (`schemas/memory.py:66-87`) |

### Inferences
- "Verified" needs care in the final document. In code it means the `verified` flag is true. The repo's own notes say most turns were probably marked in bulk and not checked by ear (`memory/handoff.md`, known problem 3), and WhatsApp messages get the flag automatically.

### Gaps
- Phase 1, 4, 5 and 6 docs were not checked line by line; they belong to other researchers.
