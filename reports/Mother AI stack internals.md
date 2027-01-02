# How Mother AI remembers, listens and speaks

Mother AI is a retrieval system with a language model on top: **MongoDB holds the words, Qdrant finds them, BGE-M3 translates between the two, and speech models sit at the edges.** A typed message is turned into numbers by BGE-M3 on this computer, matched in Qdrant, expanded into full transcript turns from MongoDB, and sent to a language model that writes the reply. Two speech-to-text (STT) systems exist and share no model: a Tamil model on Kaggle that produced the stored transcripts, and a live microphone path that **currently has no recogniser and falls back to a fixed placeholder sentence**. Text-to-speech (TTS) clones a voice with IndicF5 on a GPU server that is started by hand. Three facts matter most when changing the system. In companion mode, retrieved private turns go to the hosted language model even when they do not match the message. The stored text marked "verified" is probably mostly unchecked machine output. The remote voice server accepts requests from anyone who has its address.

**How to read this document.** Links to files in this repository describe what the code does, checked on branch `feat/chat-ui` at commit `608f24d` on 1 January 2027. Web links describe how the technology works in general. **Inferred** marks a conclusion drawn from code or documentation that nobody has observed. **Not measured** marks a missing number. All examples use invented data. The private `.env` file, `data/` and `models/` were not opened, so "in use" settings come from the project's own notes.

**Contents**

1. [The system at a glance](#1-the-system-at-a-glance)
2. [One typed message, end to end](#2-one-typed-message-end-to-end)
3. [Preparing the data: from calls to databases](#3-preparing-the-data-from-calls-to-databases)
4. [MongoDB: the source of truth](#4-mongodb-the-source-of-truth)
5. [BGE-M3: turning text into numbers](#5-bge-m3-turning-text-into-numbers)
6. [Qdrant and hybrid search](#6-qdrant-and-hybrid-search)
7. [Live speech-to-text](#7-live-speech-to-text)
8. [Text-to-speech and voice cloning](#8-text-to-speech-and-voice-cloning)
9. [How each part fails](#9-how-each-part-fails)
10. [Known gaps and doc mismatches](#10-known-gaps-and-doc-mismatches)
11. [Conclusion](#11-conclusion)
12. [Sources](#12-sources)

---

## 1. The system at a glance

```mermaid
flowchart TB
    subgraph PC["This computer (ports on 127.0.0.1)"]
        UI["Angular UI + nginx<br/>port 4200"]
        API["FastAPI backend<br/>port 8000"]
        BGE["BGE-M3 on CPU<br/>inside the backend process"]
        MDB[("MongoDB<br/>port 27017<br/>full text and chat history")]
        QD[("Qdrant<br/>port 6333<br/>vectors")]
        UI --> API
        API --> BGE
        API --> MDB
        API --> QD
    end
    subgraph OUT["Outside this computer"]
        LLM["Hosted LLM<br/>(Gemini, per project notes)"]
        TTS["IndicF5 voice server<br/>Kaggle or Colab GPU"]
        BATCH["Batch transcription<br/>Kaggle GPU"]
    end
    API -- "message, history,<br/>retrieved turns" --> LLM
    API -- "reply text, reference<br/>clip and its transcript" --> TTS
    BATCH -. "transcripts, reviewed,<br/>then loaded" .-> MDB
```

| Part | Its one job here | Where it runs |
| :--- | :--- | :--- |
| MongoDB 7 | Keep every turn, its metadata and the chat history | Local container |
| Qdrant 1.21.0 | Find the chunks closest to a question | Local container |
| BGE-M3 | Turn text into a meaning vector and a keyword vector | Backend process, CPU |
| pyannote 3.1 + IndicConformer | Split recorded calls by speaker and write the Tamil text | Kaggle GPU, offline |
| faster-whisper | Turn a microphone message into text | Intended for the local CPU; **not installed** |
| IndicF5 | Speak a reply in a cloned voice | Kaggle/Colab GPU, or slowly on this CPU |
| LLM | Write the reply | Whatever `LLM_BASE_URL` names |

A **persona** is one of the two people the AI imitates, `mother` or `sister`. Each has its own MongoDB database, Qdrant collection and voice folder ([personas.yaml](../backend/app/core/personas.yaml)), and the registry refuses two personas that share any of them ([personas.py:94-104](../backend/app/core/personas.py#L94-L104)). One BGE-M3 model serves both ([deps.py:77-93](../backend/app/api/deps.py#L77-L93)).

Docker Compose starts four containers: the two databases, the backend and the UI ([docker-compose.yml:1-64](../docker/docker-compose.yml#L1-L64)). The backend waits for MongoDB to be *healthy* but for Qdrant only to be *started*, because Qdrant has no health check. An optional `share` profile adds a password page and a public Cloudflare tunnel ([docker-compose.yml:66-95](../docker/docker-compose.yml#L66-L95)).

Nothing heavy happens at start-up. Database connections, indexes and the model are all created on first use. The project's notes record about 27 s for the first search while BGE-M3 loads ([handoff.md](../memory/handoff.md)), which is why nginx waits up to 300 s for an answer ([nginx.conf:12-17](../frontend/nginx.conf#L12-L17)).

---

## 2. One typed message, end to end

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant M as MongoDB
    participant B as BGE-M3
    participant Q as Qdrant
    participant L as LLM
    U->>A: POST /api/v1/chat (persona, message, session)
    A->>M: last 6 exchanges of this session
    A->>B: encode the cleaned query
    B-->>A: dense vector + sparse vector
    A->>Q: two searches, fused inside Qdrant
    Q-->>A: top 5 chunks with segment IDs
    A->>M: full turns for those IDs
    M-->>A: turn text, speaker, date, time
    A->>L: rules + personality + turns + history + message
    L-->>A: draft reply
    A->>A: check citations and blocked claims
    A->>M: save the exchange as "generated"
    A-->>U: reply and sources
```

1. **Persona and services.** The request resolves to a persona, that persona's cached `MemoryManager` and an LLM client ([deps.py:42-151](../backend/app/api/deps.py#L42-L151)).
2. **Identity shortcut.** Questions such as "are you my mother?" match fixed patterns and get a fixed notice that this is an AI. No history, search or LLM call follows ([chat_service.py:95-144](../backend/app/intelligence/chat_service.py#L95-L144)).
3. **History.** The last six exchanges of the session come from MongoDB ([chat_service.py:146-153](../backend/app/intelligence/chat_service.py#L146-L153)).
4. **Search.** The message goes through hybrid search, explained in [section 6](#6-qdrant-and-hybrid-search). The result carries a `relevant` flag saying whether anything was a strong match ([chat_service.py:155-167](../backend/app/intelligence/chat_service.py#L155-L167)).
5. **Prompt.** Three system blocks (rules, personality, memories), then the history, then the message ([prompt_builder.py:200-264](../backend/app/intelligence/prompt_builder.py#L200-L264)). Each memory line carries IDs, time, speaker and up to 400 characters of a turn.
6. **LLM call.** An HTTP POST to `<LLM_BASE_URL>/chat/completions`, with up to two retries after HTTP 429, 502, 503 or 504 ([llm.py:161-217](../backend/app/intelligence/llm.py#L161-L217)).
7. **Validation.** Citations move out of the text into `sources`. Empty replies and claims to be human are replaced ([response_validator.py:281-344](../backend/app/intelligence/response_validator.py#L281-L344)).
8. **Save, then answer.** The exchange is stored with `memory_type="generated"` before the browser gets it ([chat_service.py:254-299](../backend/app/intelligence/chat_service.py#L254-L299)).

### Companion mode and recall mode treat weak matches differently

Both personas use **companion mode**, which speaks as the person. **Recall mode**, which reports what was said, applies in evaluation, with the offline fallback, or when `use_rag=false` ([chat_service.py:176-182](../backend/app/intelligence/chat_service.py#L176-L182)).

| | Companion | Recall |
| :--- | :--- | :--- |
| Search found nothing relevant | Weak matches **stay in the prompt** as style examples and the LLM is still called | Matches are dropped, the LLM is skipped, a fixed "could not find" reply is used |
| `sources` in the answer | Only memories the reply cited | All retrieved results |
| Reply with no citation | Allowed, marked `grounded=false` | Allowed; marked as an abstention if the text only says nothing was found |

> **Privacy consequence.** In companion mode, **private transcript turns are sent to the LLM even when they are unrelated to the message**. The code comment says weak matches are "useful only as style examples" ([chat_service.py:183-185](../backend/app/intelligence/chat_service.py#L183-L185)), and the prompt tells the model never to use them as facts ([prompt_builder.py:236-242](../backend/app/intelligence/prompt_builder.py#L236-L242)). That limits how they are used, not whether they leave the computer. For a normal message from the UI, only two things stop it: an identity question, or no result passing the low weak-match filter in [section 6](#6-qdrant-and-hybrid-search). At the default settings the upper bound is 5 chunks × 8 turns × 400 characters = 16,000 characters of transcript per message, plus history. With hosted Gemini in use ([project-summary.md](../memory/project-summary.md)), "good morning" can send family conversations to a third party.

`grounded=true` means the reply cited an ID that was really retrieved. The check compares IDs, not meaning, so it does not prove that the sentence matches the evidence ([response_validator.py:298-343](../backend/app/intelligence/response_validator.py#L298-L343)).

---

## 3. Preparing the data: from calls to databases

```mermaid
flowchart TB
    MP3["Call recordings<br/>(read-only)"] --> FF["FFmpeg<br/>16 kHz mono WAV"]
    FF --> DIA["pyannote 3.1<br/>who spoke when"]
    DIA --> ASR["IndicConformer<br/>Tamil text per turn"]
    ASR --> DRAFT["Draft JSONL<br/>indic_text"]
    DRAFT --> REV["Audio Validator<br/>name speakers, accept, edit or reject"]
    REV --> EXP["Transcript exporter<br/>accepted rows only"]
    WA["WhatsApp export<br/>(sister only)"] --> PARSE["Text parser"]
    EXP --> CUR["Curated JSONL"]
    PARSE --> CUR
    CUR --> LOAD["Loader"]
    LOAD --> MDB[("MongoDB")]
    LOAD --> CH["Chunking + BGE-M3"] --> QD[("Qdrant")]
```

### 3.1 Audio becomes turns, and turns become draft text

**Normalising.** FFmpeg converts each recording to 16,000 samples per second, one channel, 16-bit ([audio_processor.py:36-48](../backend/app/ingestion/audio_processor.py#L36-L48)). Very quiet or clipped files (sound too loud to record cleanly) are flagged. No noise reduction is applied.

**Diarization** means splitting a recording by speaker. Notebook 02 (cell 7) runs `pyannote/speaker-diarization-3.1` and forces exactly two speakers. It drops turns under 0.35 s, joins neighbouring turns of one speaker separated by 0.40 s or less, and flags a turn as overlapping if the other person talks over it for more than 0.05 s ([notebook 02](../notebooks/02_batch_transcription.ipynb)).

*Worked example, invented times:*

| Raw turns from pyannote | After the rules |
| :--- | :--- |
| A 1.00–3.20, A 3.50–5.00 | Gap 0.30 s, so one turn: A 1.00–5.00 |
| B 4.80–6.00 | Overlaps A by 0.20 s, so both turns are flagged `overlapping` |
| A 6.10–6.40 | 0.30 s long, so dropped |

The drop happens before the join, so a short sound between two turns is lost rather than absorbed. A third voice on speakerphone gets folded into one of the two labels (**inferred** from the fixed count).

**Transcription.** Each turn is cut at its exact times and passed to AI4Bharat's `indicconformer_stt_ta_hybrid_ctc_rnnt_large` with the language fixed to Tamil (notebook 02, cell 8). The text goes into `indic_text`, a draft field. Whisper `large-v3` was used only in the pilot, for comparison.

### 3.2 How these two models work inside

Both speech models start from a **log-mel spectrogram**: a picture of how much energy each pitch band holds over time. A 25 ms window slides forward 10 ms at a time ([Whisper paper](https://arxiv.org/pdf/2212.04356)). So 2.0 s of audio, 32,000 raw samples, becomes about 200 columns, called frames.

**pyannote** works in three stages:

1. A small network looks at 10 s of audio and labels each frame with one of seven classes: silence, speaker 1, 2 or 3, or a pair talking together ([segmentation model card](https://huggingface.co/pyannote/segmentation-3.0)).
2. A second network turns each voice in each window into a vector, so that similar voices get similar vectors ([embedding model card](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)).
3. Clustering joins similar vectors until the requested number of speakers remains ([clustering code](https://raw.githubusercontent.com/pyannote/pyannote-audio/3.3.2/pyannote/audio/pipelines/clustering.py)).

`SPEAKER_00` is therefore only a cluster number inside one file. It has no link to `SPEAKER_00` in the next call, which is why a person must name the speakers for every recording.

**IndicConformer** is an encoder plus a decoder. The encoder has 17 **Conformer** blocks, which combine attention (long-range context) with convolution (local sound patterns), about 120 million parameters in all ([model card](https://huggingface.co/ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large), [Conformer paper](https://ar5iv.labs.arxiv.org/html/2005.08100)). The project selects its **RNN-T** decoder. At each step this combines the current sound with the text written so far and emits either a piece of text or a "blank" ([Graves 2012](https://ar5iv.labs.arxiv.org/html/1211.3711)). A blank means "move to the next frame" ([decoding code](https://raw.githubusercontent.com/AI4Bharat/NeMo/8dce88cf8e94963e2033c3137f7b9993b51db88a/nemo/collections/asr/parts/submodules/rnnt_greedy_decoding.py)):

```text
frame 1:  blank                 -> next frame
frame 2:  "va"                  -> write it, stay on frame 2
frame 2:  blank                 -> next frame
frame 3:  "nga", then blank     -> next frame
result:   "vanga"
```

Because output is tied to audio frames, this design is less prone than Whisper to writing long passages nobody said (**inferred** from the two architectures). It still gets words wrong.

### 3.3 "Verified" means accepted, not checked by ear

In the Audio Validator, a person confirms which speaker label is whom, helped by a guess based on voice pitch, and then accepts, edits or rejects each turn. Accepting copies the text box into `text_original` and sets `verified: true` ([index.html:487-498](../tools/audio_validator/static/index.html#L487-L498)). The box is pre-filled with the machine draft, so **accepting without editing makes raw ASR text the "original" text**. No playback is recorded. A batch route can also set `verified` on up to 5,000 rows per call ([app.py:85-86](../tools/audio_validator/app.py#L85-L86)).

The project's records show how much that matters. Mother's verified count went from 122 to 16,475 in one day, and sister's three files went from zero to about 90,000 ([handoff.md](../memory/handoff.md)). The notes conclude that the text should be treated as mostly unchecked ASR output. WhatsApp messages are marked verified automatically ([text_processor.py](../backend/app/ingestion/text_processor.py)).

No word error rate (**WER**, the share of words wrong) has been recorded for this project's audio, and the model card gives none. Published work gives a sense of scale:

| Test | Kind of speech | Tamil WER |
| :--- | :--- | :--- |
| [FLEURS](https://arxiv.org/pdf/2212.04356) | Read aloud | Whisper medium 23.1, large-v2 17.5 |
| [IndicVoices](https://aclanthology.org/2024.findings-acl.639.pdf) | Natural, some 8 kHz calls | Whisper 78.4, AI4Bharat's IndicASR 31.2 |

IndicASR is a *related multilingual* model, not the one used here, and it was trained on data from the same project as the test, which favours it. The lesson is the gap between read and natural speech, not a prediction for these calls.

### 3.4 The loader fills MongoDB first, then Qdrant

The exporter keeps a row only if it is verified, not rejected, has text and has a speaker ([transcript_exporter.py:77-86](../backend/app/ingestion/transcript_exporter.py#L77-L86)). `python -m app.memory.loader --persona <id>` then does the following ([memory_manager.py:254-331](../backend/app/memory/memory_manager.py#L254-L331)):

1. Create the MongoDB indexes and, if missing, the Qdrant collection.
2. Check every record; one bad record stops the load before any data is written.
3. Write conversations, turns, memories and observations to MongoDB.
4. For each conversation: delete its old chunks in Qdrant, build new ones, embed them, store them.
5. Embed and store any hand-written memories. Neither persona has any yet.

At a documented 0.4 s per passage, 17,000 passages take about 2 hours ([phase-2-memory-rag.md:72](../docs/phase-2-memory-rag.md#L72)). MongoDB is therefore complete long before Qdrant is. An interrupted load leaves the two out of step, and running it again should repair that (**inferred**, not tested).

One flag needs care: `--recreate-collection` drops the Qdrant collection *before* records are checked ([loader.py:185-195](../backend/app/memory/loader.py#L185-L195)). A bad record can then leave a persona with an empty collection.

### 3.5 Chunking groups turns so that a match has context

A single turn such as "yes, tomorrow" means little alone. A **chunk** is a window of neighbouring turns, stored and searched as one unit. With the defaults, a window normally holds 7 turns, or 8 if the seventh ends in a question mark, so that the answer stays with its question. Each window repeats the last 2 turns of the one before ([chunking.py:246-298](../backend/app/memory/chunking.py#L246-L298)).

*Worked example: a 20-turn invented conversation, run through the project's chunker.*

| | Chunk 1 | Chunk 2 | Chunk 3 | Chunk 4 |
| :--- | :--- | :--- | :--- | :--- |
| No questions | 1–7 | 6–12 | 11–17 | 16–20 |
| Turn 7 ends in "?" | 1–8 | 7–13 | 12–18 | 17–20 |

A date change or a silence over 300 s starts a new chunk without overlap, provided the current window already has 3 turns. The text that gets embedded is one `speaker: text` line per turn ([chunking.py:162](../backend/app/memory/chunking.py#L162)). One unverified turn makes the whole chunk `uncertain` ([chunking.py:96-118](../backend/app/memory/chunking.py#L96-L118)).

---

## 4. MongoDB: the source of truth

### 4.1 Its job here

MongoDB holds every turn as its own record. Qdrant holds vectors and a joined copy of each chunk's text. That makes MongoDB necessary at question time, not only for storage: a search finds chunk IDs in Qdrant, then reads the actual turns from MongoDB.

| Collection | One document is | Key index |
| :--- | :--- | :--- |
| `conversations` | One call or WhatsApp chat | `conversation_id`, unique |
| `segments` | One turn: speaker, times, text, `verified` | `segment_id`, unique; also `conversation_id` + `turn_index` |
| `memories` | One hand-written fact | `memory_id`, unique |
| `personality_observations` | One speech pattern with evidence | `observation_id`, unique |
| `chat_history` | One user message and its AI reply | `chat_id`, unique; also `session_id` + `created_at` |

Full index list: [mongodb.py:163-192](../backend/app/database/mongodb.py#L163-L192). Field contracts: [memory.py:43-137](../backend/app/schemas/memory.py#L43-L137) and [chat.py:123-146](../backend/app/schemas/chat.py#L123-L146).

Mother's database holds 16,475 turns in 626 conversations. Sister's holds 90,376 call turns plus 5,316 WhatsApp turns in 310 conversations ([handoff.md](../memory/handoff.md)).

### 4.2 How this code uses it

**Fetching evidence.** The search collects the segment IDs of all surviving chunks and asks for them in one query, `{"segment_id": {"$in": [...]}}`. It then puts the answers back into chunk order ([mongodb.py:324-337](../backend/app/database/mongodb.py#L324-L337)). With 5 chunks of up to 8 turns, that is at most about 40 lookups in one round trip.

**Loading safely twice.** Each record is written with `ReplaceOne({key: id}, document, upsert=True)`. **Upsert** means "replace it if it exists, insert it if not". Records go in batches of 1,000 ([mongodb.py:194-223](../backend/app/database/mongodb.py#L194-L223)).

*Worked example, invented:*

```text
1st load:  segment_id "demo_seg_0001", text "Come home soon"   -> inserted   (1 document)
2nd load:  segment_id "demo_seg_0001", text "Come home soon!"  -> replaced   (still 1 document)
3rd load:  file no longer contains "demo_seg_0001"             -> nothing happens (still 1 document)
```

The third line is the catch. **Loads never delete.** A turn removed from the files stays in MongoDB, and a new batch that reuses old IDs overwrites unrelated turns. [docs/personas.md](../docs/personas.md) describes the manual clean-up.

**Protecting the evidence.** A chat record must be marked `generated` and AI-generated, or the write fails ([mongodb.py:38-51](../backend/app/database/mongodb.py#L38-L51)). Qdrant refuses generated records too ([qdrant.py:212-220](../backend/app/database/qdrant.py#L212-L220)). The AI's replies therefore cannot become "memories".

**Sessions.** A session is only a shared `session_id`; there is no sessions collection. The browser keeps the visible conversation in `sessionStorage` until the tab closes. "New conversation" clears the browser copy, while MongoDB keeps the old exchanges with no expiry and no delete endpoint ([conversation.ts:150-156](../frontend/src/app/core/conversation.ts#L150-L156)).

### 4.3 How MongoDB works inside

**Documents.** MongoDB stores **BSON**, a binary form of JSON with more types and a 16 MiB limit per document ([Documents](https://www.mongodb.com/docs/v7.0/core/document/)). An array is stored as a small document with keys "0", "1" and so on ([BSON spec](https://bsonspec.org/spec.html)).

**Indexes are B-trees.** A **B-tree** is a sorted tree with many branches per level. To find `demo_seg_0420`, the engine reads the root page, follows the branch covering that range, and reaches the entry in a few steps instead of checking every document ([WiredTiger B-trees](https://source.wiredtiger.com/11.2.0/arch-btree.html)):

```text
root:   [ ...0001 – 0399 ]   [ 0400 – 0799 ]   [ 0800 – ... ]
                                   |
leaf:                 0418 | 0419 | 0420 -> document location
```

A **compound index** on `(conversation_id, turn_index)` is sorted by conversation first and by turn within it. One conversation's turns therefore sit next to each other, already in order. The price is that every insert must update every index ([Indexes](https://www.mongodb.com/docs/v7.0/indexes/)). Several indexes here serve no current query, for example `speaker` and `language` on `segments`.

**The storage engine is WiredTiger.** It keeps recently used pages in a memory cache, by default the larger of 50% of (RAM − 1 GB) or 256 MB, and compresses collection data on disk with snappy ([WiredTiger in MongoDB](https://www.mongodb.com/docs/v7.0/core/wiredtiger/)).

**Reading while writing.** Each operation sees a **snapshot**, a consistent view of the data. Writers are controlled per document, so two clients can change different documents at once ([WiredTiger in MongoDB](https://www.mongodb.com/docs/v7.0/core/wiredtiger/)). A change to one document is all-or-nothing, but a batch of many is not ([Atomicity](https://www.mongodb.com/docs/v7.0/core/write-operations-atomicity/)). A search during a load can therefore see half of it.

**Surviving a crash.** Changes first go to a **journal**, an append-only log written to disk every 100 ms ([Journaling](https://www.mongodb.com/docs/v7.0/core/journaling/)). Every 60 s a **checkpoint** writes a complete recoverable state. After a crash, MongoDB loads the last checkpoint and replays the journal:

```text
12:00:00  checkpoint
12:00:20  chat exchange saved -> in the journal
12:00:41  power cut
restart   load 12:00:00 state, replay journal -> exchange is back
```

**Inferred:** at most about 100 ms of writes is at risk in a hard crash. The documentation suggests less, since a standalone server's default confirms a write after the journal reaches disk ([Write concern](https://www.mongodb.com/docs/v7.0/reference/write-concern/)). Neither was tested.

### 4.4 Limits to know

- **No password.** MongoDB does not require a login by default ([Configuration](https://www.mongodb.com/docs/v7.0/reference/configuration-options/)), and Compose sets none. Binding to `127.0.0.1` keeps other machines out, not other programs on this computer.
- **One server, no replica.** Automatic write retries need a replica set ([Retryable writes](https://www.mongodb.com/docs/v7.0/core/retryable-writes/)), so a dropped connection becomes an error.
- **No backup procedure was found.** Transcripts can be reloaded from the curated files. `chat_history` exists only in the `mongo_data` volume.
- **Version 7.0 support ends on 31 August 2027** ([MongoDB lifecycle](https://www.mongodb.com/legal/support-policy/lifecycles)).

---

## 5. BGE-M3: turning text into numbers

### 5.1 Its job here

Computers compare numbers, not meanings. An **embedding** is a list of numbers that places a text in a space where similar texts sit close together. BGE-M3 is the model that makes them, for every chunk at load time and for every question at search time. It produces two kinds in one pass:

| Output | What it is | Good at |
| :--- | :--- | :--- |
| **Dense** vector | 1,024 numbers describing the whole text | Meaning, paraphrases, crossing languages |
| **Sparse** vector | A weight for each word piece that occurs | Exact words, names, places |

### 5.2 How this code uses it

The model loads once, on first use, on the CPU in full precision ([embeddings.py:557-563](../backend/app/memory/embeddings.py#L557-L563)). Documents and questions take the same path, and both outputs are scaled to length 1 ([embeddings.py:588-644](../backend/app/memory/embeddings.py#L588-L644)). BGE-M3 can also produce a vector per token (**multi-vector** or ColBERT output); the project turns that off.

> **Input stops at 512 tokens.** A **token** is a word or piece of a word. BGE-M3 supports 8,192 tokens, but the project passes no `max_length` ([embeddings.py:610-616](../backend/app/memory/embeddings.py#L610-L616)), and the installed FlagEmbedding 1.4.2 library then uses 512 and cuts off the rest without warning. The end of a long chunk is stored and shown but cannot be found by search. How many real chunks exceed the limit is **not measured**.

Loading and searching must use the same backend. A hash-based `local_fallback` exists for tests, and its vectors have nothing in common with BGE-M3's. The setting `auto` picks it silently when FlagEmbedding is not installed ([embeddings.py:733-759](../backend/app/memory/embeddings.py#L733-L759)).

Each question costs two passes through the model, because the library runs the first batch of every call twice to check memory. The project groups up to 256 texts per call to spread that cost ([embeddings.py:533-535](../backend/app/memory/embeddings.py#L533-L535)). The grouping rarely helps loads, since each conversation is a separate call (**inferred**).

### 5.3 How the model works inside

BGE-M3 is a **transformer**: a stack of 24 layers in which every token repeatedly looks at every other token and updates its own 1,024-number description ([model configuration](https://huggingface.co/BAAI/bge-m3/blob/main/config.json)). After the last layer, each token's numbers reflect the whole text around it. The two outputs are read off that final state ([BGE-M3 paper](https://arxiv.org/html/2402.03216)):

- **Dense:** take the numbers of a special first token, which training has taught to summarise the text, and scale them to length 1.
- **Sparse:** pass each token's numbers through one small learned layer that gives a single weight. Negative weights become 0. A repeated token keeps its largest weight. Because the weight depends on context, it is smarter than counting words.

*Dense worked example, with 3 numbers instead of 1,024.* **Cosine similarity** of vectors of length 1 is the sum of the products:

```text
question  (0.6, 0.8, 0.0)
passage   (0.8, 0.6, 0.0)     0.6×0.8 + 0.8×0.6 + 0×0 = 0.96   close in meaning
passage   (0.0, 0.0, 1.0)     0 + 0 + 0               = 0.00   unrelated
```

*Sparse worked example, invented weights.* Only words on both sides count:

| Token | Question, raw | Question, scaled | Passage, raw | Passage, scaled | Product |
| :--- | :--- | :--- | :--- | :--- | :--- |
| வேலை (work) | 0.30 | 0.949 | 0.20 | 0.743 | **0.705** |
| எப்படி (how) | 0.10 | 0.316 | – | – | 0 |
| இருக்கு (is) | – | – | 0.15 | 0.557 | 0 |
| நல்லா (well) | – | – | 0.10 | 0.371 | 0 |

The sparse score is 0.705. The paper uses the raw product, here 0.30 × 0.20 = 0.06. The project scales both sides first, so its scores run from 0 to 1. The cutoffs in the next section only make sense on that scale.

**Training.** The model first learned from 1.2 billion text pairs across 194 languages, including translations. It was then fine-tuned so that its combined dense, sparse and multi-vector score teaches each separate output to rank better ([BGE-M3 paper](https://arxiv.org/html/2402.03216)). Translation pairs are why an English question can match a Tamil passage at all.

### 5.4 Why Tanglish needs its own step

**Tanglish** is Tamil typed in Latin letters. The public [BGE-M3 tokenizer](https://huggingface.co/BAAI/bge-m3/blob/main/tokenizer.json) splits the two spellings of one word into different pieces:

| Typed | Pieces | Same word in Tamil script | Pieces |
| :--- | :--- | :--- | :--- |
| `velai` | `vel`, `ai` | `வேலை` | `வேலை` |
| `saptiya` | `sap`, `tiya` | `சாப்பிட்டியா` | `சாப்பிட்ட`, `ி`, `யா` |

They share no pieces, so the **sparse score is exactly zero**, however good the model is. The dense score is weak too (**inferred**): the base model saw 36 million tokens of romanised Tamil against 595 million of Tamil script ([XLM-R paper, table 6](https://ar5iv.labs.arxiv.org/html/1911.02116)).

The project's answer is a small rule-based converter that runs before embedding, with no model and no network ([tanglish.py:116-180](../backend/app/memory/tanglish.py#L116-L180)). It collects every Tamil word in the persona's own transcripts, reduces both spellings to a rough sound key, and picks the closest word:

```text
velai  -> sound key "velai" -> consonants "vl"
வேலை   -> sound key "velai" -> consonants "vl"   distance 0 -> match
"velai eppadi iruku"  becomes  "வேலை எப்படி இருக்க"
```

This raised mother's Tanglish **Recall@5** from 0.16 to 0.88 on held-back questions, before the relevance cutoffs ([handoff.md](../memory/handoff.md)). Recall@5 here is the share of questions with at least one right result in the top five.

---

## 6. Qdrant and hybrid search

### 6.1 Its job here

Qdrant is a **vector database**: given a question's vectors, it returns the stored chunks with the closest ones. Each persona has one collection, holding a dense vector, a sparse vector and a **payload** (attached fields such as IDs, dates and the chunk text) for every chunk ([qdrant.py:112-131](../backend/app/database/qdrant.py#L112-L131)). Everything else is left at Qdrant's defaults.

### 6.2 One search, step by step

```mermaid
flowchart TB
    Q["Question"] --> N["Clean up text"]
    N --> T{"Tanglish?"}
    T -- "yes" --> C["Convert to Tamil script"]
    T -- "no" --> E["BGE-M3"]
    C --> E
    E --> D["Dense search<br/>top 20"]
    E --> S["Sparse search<br/>top 20"]
    D --> R["RRF fusion in Qdrant, k = 2<br/>top 5"]
    S --> R
    R --> W["Drop if dense below 0.25<br/>AND sparse below 0.15"]
    W --> F["relevant = any dense at least 0.54<br/>OR any sparse at least 0.27"]
    F --> M["Fetch full turns<br/>from MongoDB"]
```

The backend sends both searches and the fusion in one request ([qdrant.py:449-472](../backend/app/database/qdrant.py#L449-L472)). If the question was converted from Tanglish and at least 1% of the persona's turns are in Latin letters, the original spelling is searched as well, making four searches ([retrieval.py:209-229](../backend/app/memory/retrieval.py#L209-L229)). WhatsApp text is why that matters for sister. Generated content is excluded in every search.

### 6.3 Fusion combines ranks, not scores

Dense and sparse scores are on different scales, so adding them would be arbitrary. **Reciprocal Rank Fusion (RRF)** uses only positions. In Qdrant, `score = sum of 1 / (k + rank)`, with ranks starting at **0** and **k = 2** by default ([RRF source, v1.21.0](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/common/reciprocal_rank_fusion.rs)). The project does not change k.

*Worked example, invented chunks.* Dense order: A, B, C, D. Sparse order: C, A, E.

| Chunk | Dense rank | Sparse rank | Calculation | RRF score | Final place |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | 0 | 1 | 1/2 + 1/3 | **0.833** | 1 |
| C | 2 | 0 | 1/4 + 1/2 | **0.750** | 2 |
| B | 1 | – | 1/3 | 0.333 | 3 |
| E | – | 2 | 1/4 | 0.250 | 4 |
| D | 3 | – | 1/5 | 0.200 | 5 |

A wins because both searches rate it highly. A small k makes first place count heavily: rank 0 gives 0.50 and rank 19 gives 0.048. The original paper used k = 60 and called the exact value "not critical" ([Cormack et al.](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)).

RRF has a blind spot: **something is always ranked first**, even for a nonsense question. The code therefore recomputes the true similarities in Python and applies two tests ([retrieval.py:259-275](../backend/app/memory/retrieval.py#L259-L275)):

| Result | Dense | Sparse | Weak filter | Counts as relevant? |
| :--- | :--- | :--- | :--- | :--- |
| A | 0.61 | 0.31 | Kept | Yes |
| C | 0.40 | 0.10 | Kept (dense is at least 0.25) | No |
| D | 0.20 | 0.05 | Dropped (both are low) | – |

One relevant result makes the whole search relevant. If only C had been found, the search would return C with `relevant=false`; companion mode would still send C to the LLM. The cutoffs 0.54 and 0.27 come from [.env.example:46-49](../.env.example#L46-L49). In code both default to 0, which switches the check off ([config.py:52-55](../backend/app/core/config.py#L52-L55)).

Each result also gets a confidence, `base × (0.5 + 0.5 × best similarity)`, with base 1.0 for verified, 0.75 for derived and 0.5 for uncertain ([retrieval.py:353-364](../backend/app/memory/retrieval.py#L353-L364)). Result A, if verified, gets 1.0 × (0.5 + 0.5 × 0.61) = 0.805. This formula can hardly fall below 0.25, so `CHAT_MIN_RETRIEVAL_CONFIDENCE=0.25` rejects almost nothing; the relevance cutoffs do the real work (**inferred**).

### 6.4 How Qdrant works inside

**Segments.** A collection is split into independent **segments**, each with its own vectors, payloads and indexes. Writes go to a log first and are then applied to segments. Background jobs merge segments, clean out deleted points and build indexes ([Storage](https://qdrant.tech/documentation/concepts/storage/), [Optimizer](https://qdrant.tech/documentation/concepts/optimizer/)).

**Two ways to search dense vectors.** An **exact scan** compares the question with every vector. It never misses, but its cost grows with the collection. **HNSW** (Hierarchical Navigable Small World) instead builds layers of graphs that link each point to near neighbours. A search starts in the sparse top layer, hops towards the question, drops a layer and refines ([HNSW paper](https://arxiv.org/abs/1603.09320)):

```text
layer 2:   o ------------------- o                 few points, long jumps
layer 1:   o ------ o ---------- o ------ o        more points
layer 0:   o - o -- o - o -- o - o - o -- o - o    every point, short steps
```

With Qdrant's default of 16 links per point, about 1 point in 16 appears in each higher layer. A segment of 10,003 points would have roughly 625 points on layer 1 and 39 on layer 2. HNSW is fast but approximate, so it can miss a close neighbour.

**Sparse search** uses an **inverted index**: for each token, a list of the points that contain it. Only points sharing a token with the question are scored, and the result is exact ([Indexing](https://qdrant.tech/documentation/concepts/indexing/)).

### 6.5 Mother is scanned exactly, sister is mixed

Qdrant builds an HNSW graph only when *one segment's* vectors reach 10,000 KB ([indexing optimizer source](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/shard/src/optimizers/indexing_optimizer.rs)). A dense vector takes 1,024 numbers × 4 bytes = 4 KB, so the threshold is **2,500 vectors per segment**. The running server's telemetry on 1 January 2027 showed:

| Collection | Points per segment | Dense index |
| :--- | :--- | :--- |
| `mother_ai_memories` (3,193) | 798, 798, 798, 799 | None: exact scan |
| `sister_ai_memories` (19,077) | 1,477 | None: exact scan |
| | 2,557 / 5,040 / 10,003 | HNSW graph |

Mother's collection totals 12,772 KB, above the threshold, yet has no graph because no single segment reaches it. **The layout was observed; the path a query takes was inferred from Qdrant's source code.** The inference is:

- **Mother: exact.** If a memory is missed, the cause is embedding, wording, chunking or cutoffs, not the index.
- **Sister: mixed.** 17,600 of 19,077 points (92%) are searched through graphs and the rest by scan. With 100 candidates examined for 20 results, large losses are unlikely. A search with `exact=true` would settle it.

The layout can change after a reload or on a computer with a different number of CPU cores.

### 6.6 Measured search quality

These are the project's own figures for hybrid search on held-back questions, not re-run for this document ([handoff.md](../memory/handoff.md)):

| Recall@5 | Mother, no cutoffs | Mother, with cutoffs | Sister, with cutoffs |
| :--- | :--- | :--- | :--- |
| Tamil | 0.92 | 0.88 | 1.0 |
| Tanglish | 0.88 | 0.76 | 0.71 (calls) |
| English | 0.62 | 0.46 | 0.29 |

The cutoffs trade missed answers for fewer false ones: they reject all 7 of mother's off-topic questions and 8 of 12 events that never happened, but only 1 of 11 small-talk messages. Sister's groups hold 8–20 questions, so small differences mean little. English is weakest because an English question shares almost no tokens with Tamil text and depends on the dense vector alone (**inferred**).

A search takes about 0.75 s for mother and 0.92 s (median) for sister's Tanglish questions. Its split between model and databases is **not measured**; the model on the CPU is probably the larger share.

---

## 7. Live speech-to-text

### 7.1 Its job here, and why it does not work yet

The live path should turn one microphone recording into a chat message. **Today it returns a fixed placeholder sentence instead of what was said.** The `auto` setting tries three options ([asr.py:299-311](../backend/app/voice/asr.py#L299-L311)):

| Order | Option | State |
| :--- | :--- | :--- |
| 1 | Remote server at `VOICE_ASR_COLAB_URL` | No notebook in this repository provides one |
| 2 | `faster-whisper` on this computer | Not installed, in `.venv` or the backend image |
| 3 | `local_fallback` | Returns a hard-coded sentence with confidence 0.65 ([asr.py:62-102](../backend/app/voice/asr.py#L62-L102)) |

Whether the private `.env` sets a remote address was not checked; the project's notes list microphone chat as not working ([handoff.md](../memory/handoff.md)).

The UI recognises the fallback and shows "Speech recognition is not set up" rather than the fake sentence ([conversation.ts:118-129](../frontend/src/app/core/conversation.ts#L118-L129)). **By then the backend has already processed that sentence as if it were real** ([voice.py:409-440](../backend/app/api/v1/voice.py#L409-L440)). With `VOICE_CHAT_RESPONDER=phase3`, it has searched memories, called the LLM, saved the exchange in `chat_history` and tried to synthesise speech. A microphone test therefore still sends private turns to the hosted LLM and stores an exchange that never happened. If the voice server is also down, the request ends in that error instead, and the UI never shows the speech-recognition message.

### 7.2 What the code does with a recording

1. The browser records one complete clip; nothing is streamed ([voice-recorder.ts](../frontend/src/app/core/voice-recorder.ts)).
2. The API accepts up to 25 MB and converts the clip to 16 kHz mono WAV, using FFmpeg for browser formats ([audio_utils.py:345-399](../backend/app/voice/audio_utils.py#L345-L399)).
3. The recogniser returns text and a language label.
4. The text goes to the same `ChatService` as typed messages, but **without a `session_id`**, so each voice message starts with no history ([chat_service.py:354-390](../backend/app/intelligence/chat_service.py#L354-L390)).
5. The reply is spoken by TTS, and everything returns in one response.

Three issues will appear once faster-whisper is installed. They come from reading the code and are not tested:

- **The model would reload for every message.** A new backend object is created per request ([deps.py:167-171](../backend/app/api/deps.py#L167-L171)) and the model is stored only on that object ([asr.py:119-135](../backend/app/voice/asr.py#L119-L135)). Fix this before judging speed.
- **Silence would cause a validation error.** An empty transcript breaks the rule that a message has at least one character.
- **`asr_confidence` is misleading.** It is Whisper's confidence in the *language*, not in the words ([asr.py:185-186](../backend/app/voice/asr.py#L185-L186)).

### 7.3 How Whisper works inside

Whisper is an **encoder–decoder transformer** ([Whisper paper](https://arxiv.org/pdf/2212.04356)). The encoder listens; the decoder writes.

1. **Fixed window.** Audio is padded or cut to 30 s: 480,000 samples, or 3,000 mel frames. A convolution halves this to 1,500 positions. A 2 s message therefore costs about as much encoder work as a 30 s one.
2. **Encoder.** Transformer layers turn those positions into vectors describing the sound in context.
3. **Decoder.** It writes one token at a time, each time looking at the encoder's output and at everything written so far:

```text
<start> <ta> <transcribe> <no timestamps>  ->  "அம்மா"  ->  "எங்க"  ->  <end>
```

At each step the decoder has several candidate tokens. **Beam search** keeps the 5 best partial sentences instead of committing to the best single token. If the result looks repetitive or improbable, Whisper tries again with more randomness ([paper, section 4.5](https://arxiv.org/pdf/2212.04356)).

Because the decoder behaves like a language model, its output is fluent even when it is wrong. One English study found entirely invented phrases in about 1% of clips, more often in recordings with long silences ([Careless Whisper](https://arxiv.org/abs/2402.08021)). **Voice activity detection (VAD)**, a small model that removes silence, reduces that risk. faster-whisper includes one, but it is off by default and this code does not turn it on ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)).

One language token governs each clip, so mixed Tamil and English is a structural weakness. In one 2025 test on synthetic mixed speech, unmodified Whisper large-v3-turbo scored 114.6 WER, more errors than there were words ([study](https://arxiv.org/pdf/2506.14177)).

### 7.4 Why "int8" makes it feasible on a laptop

faster-whisper runs the same model on **CTranslate2**, an engine built for speed. The project asks for `medium` in **int8**: each weight is stored in 1 byte instead of 4. Each row gets a scale of 127 ÷ its largest absolute value ([quantization docs](https://opennmt.net/CTranslate2/quantization.html)):

```text
weights       0.50   -1.27    0.02
scale         127 / 1.27 = 100
stored          50    -127       2
```

The library's published CPU test, with the `small` model on a faster desktop chip, took 1 min 42 s in int8 against 6 min 58 s for the original Whisper ([benchmark](https://github.com/SYSTRAN/faster-whisper)). `medium` has roughly three times the parameters of `small`. Its speed on this laptop is **not measured**.

---

## 8. Text-to-speech and voice cloning

### 8.1 Its job here

TTS turns a reply into speech in the persona's voice. It runs only when the user clicks to listen, or after a voice message. The only real model is **IndicF5**. XTTS-v2 is excluded because its supported languages do not include Tamil ([XTTS-v2 card](https://huggingface.co/coqui/XTTS-v2)), and Indic-Speak because it cannot clone a voice ([Indic-Speak card](https://huggingface.co/bodhan-ai/indic-speak)).

> **Permission is still an open item.** IndicF5's terms allow cloning only voices for which the user has explicit permission ([model card](https://huggingface.co/ai4bharat/IndicF5)). The project's plan still lists "Confirm permission to clone each voice" as undone ([handoff.md](../memory/handoff.md)).

### 8.2 What the code does

```mermaid
flowchart LR
    T["Reply text"] --> API["Backend"]
    R["Persona's reference clip<br/>+ exact transcript"] --> API
    API -- "HTTP POST, no login<br/>through a public tunnel" --> S["GPU server<br/>notebook 03"]
    S --> F["IndicF5"]
    F -- "24 kHz WAV" --> API
    API --> D["Save WAV + JSON label"]
    D --> B["Browser plays it"]
```

1. The backend picks the persona's reference clip, the alphabetically first `<speaker>_ref_*.wav`, and the `.txt` file beside it ([personas.py:84-88](../backend/app/core/personas.py#L84-L88)). The exporter numbers clips by how close they are to 8 s, so clip 01 is the best *length*, not the best sound ([dataset_exporter.py:166-174](../backend/app/voice/dataset_exporter.py#L166-L174)).
2. It converts the clip to 16 kHz and posts it with the text and transcript to `VOICE_TTS_COLAB_URL` ([tts.py:245-313](../backend/app/voice/tts.py#L245-L313)).
3. The answer is saved with a JSON file marking it AI-generated ([tts.py:378-425](../backend/app/voice/tts.py#L378-L425)). The WAV itself carries no spoken notice or watermark.

`auto` checks only whether a URL is *configured*, not whether the server is alive ([tts.py:331-375](../backend/app/voice/tts.py#L331-L375)). A dead address gives a 503 error, with no retry and no fallback. With no URL at all, the backend produces **test tones**, which are not speech; the UI labels them as such. Any persona other than `mother` is refused if it has no clip, so that one person's words are never spoken in another's voice ([voice.py:72-83](../backend/app/api/v1/voice.py#L72-L83)).

Two servers offer the same interface:

| | Notebook 03 | [tools/indicf5_local](../tools/indicf5_local/README.md) |
| :--- | :--- | :--- |
| Runs on | Kaggle or Colab GPU | This computer, CPU or GPU |
| Reached through | Public ngrok or Cloudflare tunnel | `127.0.0.1:8020` only |
| Authentication | **None** | None, but not reachable from outside |
| Speed | Not recorded | Expected 15–30+ s per short sentence; no measurement found |

> **The remote server is open.** The client sends no key and the notebook checks none ([tts.py:255-273](../backend/app/voice/tts.py#L255-L273); [notebook 03](../notebooks/03_tts_voice_evaluation.ipynb), cell 9). While the tunnel runs, anyone with the address can generate audio with IndicF5. In a `mother` session, a request without a clip can also use the notebook's own stored clip of her voice. Every normal request also sends a voice clip, its transcript and the reply text through the tunnel provider. A shared secret header would be a small fix.

### 8.3 How IndicF5 works inside

IndicF5 follows the F5-TTS design. It treats cloning as **filling in a gap**: "here is a recording and its words, followed by more words; draw the missing sound." Details below come from the [F5-TTS paper](https://arxiv.org/html/2410.06885) and AI4Bharat's [public code](https://github.com/AI4Bharat/IndicF5). The packaged model file on Hugging Face is access-restricted and was not read, so exact run-time settings are likely but unconfirmed.

```mermaid
flowchart LR
    RA["Reference clip"] --> RM["Mel spectrogram<br/>93.75 frames per second"]
    TX["Reference text + new text"] --> TE["Text encoder"]
    N["Random noise"] --> DIT["Diffusion Transformer<br/>32 steps, 2 passes each"]
    RM --> DIT
    TE --> DIT
    DIT --> CUT["Cut off the reference part"]
    CUT --> V["Vocos vocoder"]
    V --> W["24 kHz sound"]
```

**Step 1: sound becomes frames.** The clip becomes a mel spectrogram with 100 pitch bands. At 24,000 samples per second and one frame every 256 samples, that is 24,000 / 256 = 93.75 frames per second.

**Step 2: guess the length.** No model predicts duration. The code assumes the new text is spoken at the reference's pace, measured in **bytes** of text ([length code](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L445)):

```text
new frames = reference frames / reference bytes × new bytes

8.0 s reference = 750 frames, with an invented transcript of 176 bytes (Tamil)
"நல்லா இருக்கியா?"   44 bytes -> 187.5 frames -> 2.0 s
"Are you well?"     13 bytes ->  55.4 frames -> 0.6 s
```

A Tamil letter takes 3 bytes and an English letter 1. With a Tamil reference, **English words get far too little time** and may sound rushed (**inferred**, not measured here). Writing them in Tamil script avoids the problem.

**Step 3: noise becomes speech.** The model uses **flow matching**: it learns, for any mixture of noise and real speech, which direction leads to the speech ([Lipman et al.](https://arxiv.org/abs/2210.02747)). *With a single number instead of a spectrogram:*

```text
start (noise) = -0.6      target (speech) = 1.0      direction = 1.0 - (-0.6) = 1.6

t = 0.00   -0.6
t = 0.25   -0.6 + 0.25 × 1.6 = -0.2
t = 0.50   -0.2 + 0.25 × 1.6 =  0.2
t = 1.00                        1.0
```

In reality the direction is predicted again at each of 32 steps, for every band of every frame. The network is a transformer that sees the noisy frames, the reference frames and the text together. No separate tool lines letters up with sounds; the model learned to do it. That is why **the reference transcript must match the clip exactly**.

Each step runs the network twice, once with the reference and text and once without, then exaggerates the difference. This **classifier-free guidance** makes the output follow the text more closely: if the guided direction is 1.6 and the unguided one is 1.0, the result is 1.6 + 2 × (1.6 − 1.0) = 2.8.

**Step 4: frames become sound.** A spectrogram records how much energy each band has, not the exact timing of the waves (**phase**). **Vocos**, a small separate network, predicts both and rebuilds the waveform ([Vocos paper](https://arxiv.org/pdf/2306.00814)).

### 8.4 What this explains

- **It is slow without a GPU.** 32 steps × 2 passes = 64 runs of a network with about 336 million parameters. An 8 s reference and 5 s of new speech make about 1,219 frames, and each run covers all of them.
- **The same text sounds different each time.** Generation starts from random noise and no seed is set. This is also why the servers try again up to three times when the output is silent.
- **A muffled clip gives a muffled voice.** The references are cut from phone calls and sent at 16 kHz, which cannot carry anything above 8 kHz. Converting to 24 kHz does not restore it.
- **Numbers and abbreviations are risky.** The project only trims the text before sending it ([tts.py:57-69](../backend/app/voice/tts.py#L57-L69)). F5-TTS's own guidance is to write numbers as words ([inference README](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/README.md)).
- **Long replies may time out.** The model splits text only at punctuation and generates the parts one after another. The default limit is 60 s ([config.py:77](../backend/app/core/config.py#L77)), while the project's guides suggest 120 s for a GPU and 180 s for the CPU server.

**Quality is not proven.** The automatic evaluation checks only that a file has sound, is not clipped and is labelled; test tones pass it too ([voice_evaluator.py:491-496](../backend/app/voice/voice_evaluator.py#L491-L496)). Likeness to the person is a human 1–5 rating, and no completed rating was found.

---

## 9. How each part fails

| What breaks | What the user sees | What to know |
| :--- | :--- | :--- |
| MongoDB down | 503 after about 2 s | The driver's default wait of 30 s is shortened to 2 s ([config.py:32](../backend/app/core/config.py#L32)) |
| Qdrant down | 503 | It has no health check, so this can also happen just after start-up |
| Qdrant collection missing | No memories, no error | Looks the same as "nothing found" ([qdrant.py:445-447](../backend/app/database/qdrant.py#L445-L447)) |
| Different embedding backend for load and search | Poor or empty results, no error | Vectors from the two backends cannot be compared |
| LLM unreachable or rate-limited | 503 after retries | An explicitly chosen remote provider has no silent fallback |
| MongoDB fails after the LLM answered | 503, and the reply is lost | Saving comes before answering |
| No speech recogniser | "Speech recognition is not set up", or the TTS error if that server is down too | The placeholder sentence was still processed and saved |
| TTS server down, typed chat | The text stays; only audio fails | Audio is requested separately |
| TTS server down, voice chat | 503, and the reply is not shown | The exchange was already saved in `chat_history` |
| Load interrupted | Some conversations cannot be found | Run the loader again |

`GET /api/v1/health` checks both databases ([health.py:13-47](../backend/app/api/v1/health.py#L13-L47)). Docker's own "healthy" status for the backend only means that the web server answers.

A failed TTS call puts the configured server address into its error text ([tts.py:274-277](../backend/app/voice/tts.py#L274-L277)), and the UI shows that text. Since the address is the only thing protecting the voice server, check screenshots before sharing them.

---

## 10. Known gaps and doc mismatches

### Where the repository's docs and the code disagree

| Document says | Code does |
| :--- | :--- |
| Hosted LLM gets "matching transcript parts" ([project-summary.md](../memory/project-summary.md)) | Companion mode also sends non-matching parts ([chat_service.py:183-205](../backend/app/intelligence/chat_service.py#L183-L205)) |
| The LLM is skipped when no memory is strong enough ([phase-3-llm-personality.md:68](../docs/phase-3-llm-personality.md#L68)) | True in recall mode only |
| Chunks are built from MongoDB ([phase-2-memory-rag.md:12-15](../docs/phase-2-memory-rag.md#L12-L15)) | The loader chunks the records it already holds in memory ([memory_manager.py:313-319](../backend/app/memory/memory_manager.py#L313-L319)) |
| Metadata filtering follows hybrid search; an optional reranker exists ([phase-2-memory-rag.md:21](../docs/phase-2-memory-rag.md#L21)) | Filters run inside each Qdrant search. The reranker is an unused hook |
| "Verified" turns are fetched ([docs/README.md:72](../docs/README.md#L72)) | All speakers' turns are fetched, verified or not, unless `verified_only` is set |
| Live speech recognition is faster-whisper ([phase-4-voice.md](../docs/phase-4-voice.md)) | It is not installed; the placeholder runs |
| Notebook 02 has an `ASR_MODEL` setting ([phase-1-dataset-audio.md:170](../docs/phase-1-dataset-audio.md#L170)) | It does not; it always runs IndicConformer |
| Evaluation targets IndicF5 and Indic-Speak ([README.md:318](../README.md#L318)) | Both servers reject Indic-Speak |
| `.env.example` is the settings template | It omits the `VOICE_ASR_*` and `VOICE_TTS_*` settings; see [config.py:67-80](../backend/app/core/config.py#L67-L80) |
| Validation and voice reports cover both personas | Two clean-minute counts look only for `speaker == "mother"`, so sister shows 0 ([voice_evaluator.py:361](../backend/app/voice/voice_evaluator.py#L361), [dataset_validator.py:152](../backend/app/ingestion/dataset_validator.py#L152)) |

### What nobody has measured

- Transcription accuracy on this project's calls, for either speech path.
- How many chunks exceed 512 tokens.
- Whether HNSW misses anything for sister.
- The time split inside a search, and Whisper's speed on this laptop.
- Whether the cloned voice sounds like the person.

### Fixes worth making first

1. **Decide the companion-mode privacy question.** Either skip search for small talk, which is already planned, or send turns only when `relevant` is true. The second loses the style examples.
2. **Add a shared secret to the voice server**, and keep its address out of error messages.
3. **Stop voice chat early when the recogniser is `local_fallback`**, before it searches, calls the LLM and saves.
4. **Set `max_length` explicitly and count chunk tokens**, so that nothing is cut off unnoticed.
5. **Pin the image versions.** `qdrant/qdrant:latest` can change on any pull.
6. **Listen to a random sample of "verified" turns.** Every later stage inherits these errors.

---

## 11. Conclusion

The parts most likely to limit this system are not the databases. Both hold small collections, and mother's dense search appears to be exact. Quality is decided earlier and later: by how accurately the calls were transcribed, by whether a Tanglish question reaches the right Tamil words, and by the cutoffs that decide what counts as evidence. An afternoon spent listening to sampled turns would teach more than tuning an index.

"Local-first" describes where the data is *stored*. Apart from the optional public link, three routes carry it out: transcript turns to the hosted LLM, voice clips to the GPU server, and recordings to Kaggle for transcription. A local LLM would close the first route, the one used on almost every message.

---

## 12. Sources

**Code and project notes.** Repository links point to the files as read on 1 January 2027. Quality figures, turn counts and timings come from [memory/handoff.md](../memory/handoff.md) and were not re-measured. The Qdrant segment layout came from read-only metadata of the running server, with no stored text read. Library behaviour (the 512-token limit and the repeated first batch) came from the installed FlagEmbedding 1.4.2 source.

**MongoDB.** [Documents](https://www.mongodb.com/docs/v7.0/core/document/) · [WiredTiger](https://www.mongodb.com/docs/v7.0/core/wiredtiger/) · [Journaling](https://www.mongodb.com/docs/v7.0/core/journaling/) · [Indexes](https://www.mongodb.com/docs/v7.0/indexes/) · [Atomicity](https://www.mongodb.com/docs/v7.0/core/write-operations-atomicity/) · [Write concern](https://www.mongodb.com/docs/v7.0/reference/write-concern/) · [B-tree architecture](https://source.wiredtiger.com/11.2.0/arch-btree.html) (WiredTiger 11.2.0; the version inside the container was not checked)

**BGE-M3.** [Paper](https://arxiv.org/html/2402.03216) · [Model card](https://huggingface.co/BAAI/bge-m3) · [XLM-R paper](https://ar5iv.labs.arxiv.org/html/1911.02116). No published score for Tamil or romanised Tamil retrieval was found.

**Qdrant.** [Hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/) · [Indexing](https://qdrant.tech/documentation/concepts/indexing/) · [Storage](https://qdrant.tech/documentation/concepts/storage/) · [Optimizer](https://qdrant.tech/documentation/concepts/optimizer/) · [HNSW paper](https://arxiv.org/abs/1603.09320) · [RRF paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf). Source links are pinned to v1.21.0, the running version.

**Speech-to-text.** [Whisper](https://arxiv.org/pdf/2212.04356) · [Conformer](https://ar5iv.labs.arxiv.org/html/2005.08100) · [RNN-T](https://ar5iv.labs.arxiv.org/html/1211.3711) · [pyannote 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) · [IndicConformer card](https://huggingface.co/ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large) · [IndicVoices](https://aclanthology.org/2024.findings-acl.639.pdf) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper)

**Text-to-speech.** [F5-TTS](https://arxiv.org/html/2410.06885) · [Flow matching](https://arxiv.org/abs/2210.02747) · [Vocos](https://arxiv.org/pdf/2306.00814) · [IndicF5 code](https://github.com/AI4Bharat/IndicF5) · [IndicF5 card](https://huggingface.co/ai4bharat/IndicF5)
