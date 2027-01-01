# BGE-M3 embeddings and Qdrant hybrid search

**How to read these notes.** **[A]** = what this project does; the citation is `file:line`, relative to `d:/1/python/project-tree`. `BE` = `backend/app`. **[B]** = how the technology works; the citation is a URL. **[LIVE]** = read-only metadata from the already-running local Qdrant on 2027-01-01 (`GET /`, `/collections/<name>`, `/telemetry?details_level=6`; counts and settings only, no payloads read). **[LIB]** = source of the installed package in `.venv/Lib/site-packages`. **[TEST]** = something I ran on invented words, outside the app. Inferences are labelled. No search was run against the real data.

`QSRC` = `https://github.com/qdrant/qdrant/blob/v1.21.0`, the exact version that is running.

---

## 1. Chunking: how turns become embedded text

### Takeaway
A chunk is a sliding window of whole speaker turns, normally 7 (8 if turn 7 ends in "?"), with 2 turns of overlap, cut early at a session break. The embedded text is `speaker: original text`, one turn per line.

### Cited Findings
**[A] Pipeline**
- The loader reads up to six JSONL files per persona: conversations, segments (calls and WhatsApp), memories, observations. Missing files are skipped. — `BE/memory/loader.py:18-21, 116-121`
- Duplicates are removed by ID; the last row wins but keeps the first position. — `BE/memory/loader.py:24-37`
- Loading stops with an error if one `conversation_id` belongs to two source files. — `BE/memory/loader.py:40-49`
- Missing `turn_index` values are filled in, and missing conversation records are synthesised. — `BE/memory/loader.py:140-172`
- Order in `ingest_dataset`: MongoDB indexes and Qdrant collection are ensured, all four record types are upserted into MongoDB, then each conversation is chunked, embedded and indexed, then curated memories. — `BE/memory/memory_manager.py:264-322`
- For each conversation, old chunks are deleted from Qdrant first, then new ones are embedded and upserted, so a re-load does not leave stale windows. — `BE/memory/memory_manager.py:175-215`

**[A] Window rules** (defaults `min=3, max=8, overlap=2`: `BE/core/config.py:44-46`)

| Rule | Behaviour | Code (`BE/memory/chunking.py`) |
| :--- | :--- | :--- |
| Bounds check | `1 <= min <= max`, `0 <= overlap < min` | 204-211 |
| Generated content | Generated conversations and turns are skipped | 217-228 |
| Order | By `turn_index`, then original position | 229-236 |
| Short conversation | Fewer than 3 turns: one chunk | 239-240 |
| Normal window | `max_turns - 1` = 7 turns, leaving room for one more | 266-267 |
| Question pairing | If turn 7 ends in `?` and no session break follows, take turn 8 as well | 268-274 |
| Last window | If 8 or fewer turns remain, take them all | 262-263 |
| Session break | Date change, or a gap over 300 s | 16, 64-77 |
| Break inside window | Cut there only if the window already has 3+ turns | 250-261 |
| Next start | `end - 2`; after a session break, exactly `end` (no overlap) | 288-291 |
| Tail | If fewer than 3 turns would remain, step back so the last window has 3 | 293-294 |

- Embedded and stored text is `"\n".join(f"{speaker}: {text_original}")`. Neither `text_normalized` nor the English translation is embedded. — `BE/memory/chunking.py:162`
- Chunk ID: `{conversation_id}_chunk_{index:04d}`. — `BE/memory/chunking.py:131`
- Chunk metadata is derived: `source_verified` only if every turn is verified; an unverified chunk becomes `uncertain`; language is `ta-en` if both occur. — `BE/memory/chunking.py:80-118, 158-161`
- Curated memories are not chunked: only `description` is embedded, one point per memory. — `BE/memory/memory_manager.py:241-252`

### Inferences
- **Average stride is about 5 turns**, and the data agrees: 16,475 / 3,193 = 5.16 (mother); (90,376 + 5,316) / 19,077 = 5.02 (sister). Turn counts are from `memory/handoff.md`; point counts are [LIVE].
- A session break after only 1 or 2 turns does not cut, so a chunk can span two sessions.
- WhatsApp turns usually have no `start`/`end` seconds, so for them only a date change can split a session (from lines 64-77).
- The label ("mother:", "sister:") is embedded in every line, so it adds the same tokens to nearly every chunk and says little about the topic.
- `mother_turns` counts only the speaker `"mother"` (`chunking.py:158`), so it is 0 or meaningless in the sister collection.

### Gaps
- Token length of real chunks was not measured (needs private text). Text over 512 tokens would be cut; see section 2.

---

## 2. Embedding in the project

### Takeaway
One BGE-M3 model, loaded lazily on CPU in float32, serves every persona and returns a 1024-number dense vector plus a sparse token-weight vector. Both are scaled to length 1. The multi-vector (ColBERT) output is switched off, and input is capped at 512 tokens, not 8192.

### Cited Findings
**[A] Backends** (`create_embedder`, `BE/memory/embeddings.py:733-759`)

| `EMBEDDING_BACKEND` | Result |
| :--- | :--- |
| `bge_m3` | Always BGE-M3; an error if it cannot load |
| `auto` (code default, `config.py:41`) | BGE-M3 if `FlagEmbedding` is installed, otherwise the fallback |
| `local_fallback` | Hash-based embedder, no model |

- `auto` checks only that the package is installed (`find_spec`). A failed model load raises an error; it does not switch to the fallback. — `BE/memory/embeddings.py:741-748, 557-563`

**[A] Loading and sharing**
- The model loads on first use, inside a `threading.Lock`, through `BGEM3FlagModel(model_name, use_fp16=False)`. — `BE/memory/embeddings.py:554-563`; `BE/core/config.py:43`
- The API keeps one embedder shared by all personas and one `MemoryManager` per persona, behind an `RLock`. — `BE/api/deps.py:35-38, 77-93`
- The load is locked; `encode()` is not. — `BE/memory/embeddings.py:588-628`
- With no device given, FlagEmbedding picks CUDA, NPU, MUSA, MPS, then CPU. The Docker image installs `torch 2.14.1+cpu`, so it uses CPU. — [LIB] `FlagEmbedding/abc/inference/AbsEmbedder.py:110-135`; `backend/Dockerfile`
- Versions in both `.venv` and the running backend container: FlagEmbedding 1.4.2, transformers 4.57.6, torch 2.14.1. — `pip list` in each
- `docker-compose.yml` mounts `../models` read-only. — `docker/docker-compose.yml`, backend volumes

**[A] Encoding**
- Call: `encode(batch, batch_size=16, return_dense=True, return_sparse=True, return_colbert_vecs=False)`. — `BE/memory/embeddings.py:546, 610-616`
- Up to 16 batches x 16 texts = 256 texts per call, because FlagEmbedding runs the first batch of every call twice to check that it fits in memory. — `BE/memory/embeddings.py:533-535, 597`; confirmed in [LIB] `inference/embedder/encoder_only/m3.py:396-437`
- FlagEmbedding sorts texts by length to reduce padding, then restores the order. — [LIB] `m3.py:392-394, 460-470`
- **Token limit.** The project passes no `max_length`; FlagEmbedding then uses 512 and truncates. — [LIB] `m3.py:67-68, 381-386`; `AbsEmbedder.py:268`
- Dense output is cut or zero-padded to `dense_dim`, then L2-normalised. — `BE/memory/embeddings.py:621-624`
- Sparse output maps token ID to weight. IDs become integer indices; non-positive and non-finite weights are dropped; **the result is L2-normalised** and sorted by index. — `BE/memory/embeddings.py:565-586, 476-492`
- Documents and queries take the same path with no instruction prefix. An empty query gives a zero vector. — `BE/memory/embeddings.py:630-644`
- Queries or embeddings are not cached. Cached in memory: the model, the managers and the Tanglish word list. — `BE/memory/embeddings.py`, `BE/api/deps.py:36-39`, `BE/memory/memory_manager.py:77`

**[A] The fallback** (`LocalMultilingualEmbedder`, `BE/memory/embeddings.py:647-730`)
- Sparse: BLAKE2b hash of each word as index, weight `1 + ln(count)`, L2-normalised.
- Dense: words (1.5), character 3-5-grams (0.45 / sqrt(number of n-grams)) and hand-written Tamil/English topic anchors (2.0) are hashed into 1024 signed buckets.
- It is not a neural model. Its vectors live in a different space from BGE-M3's, so loading and searching must use the same backend.

### Inferences
- **Sparse scores differ from the paper.** The paper uses a raw dot product. Because the project scales both sides to length 1, its sparse score is a cosine between 0 and 1. The 0.15 and 0.27 cutoffs only make sense on that scale.
- **A single query costs two model passes** (probe plus real run). This is the "fixed cost per call" mentioned at `BE/memory/retrieval.py:214`.
- `index_conversation` calls the embedder once per conversation (`memory_manager.py:204, 313-319`), so the 256-text grouping helps only long conversations; each short one still pays for a repeated batch.
- Nothing serialises concurrent `encode()` calls, so simultaneous searches would compete for the same CPU cores.

### Gaps
- `docs/phase-2-memory-rag.md:72` gives about 0.4 s per passage on this laptop, and `memory/handoff.md` gives 27 s for the first search while the model loads. I did not re-measure either.

---

## 3. Qdrant setup in the project

### Takeaway
Each persona has one collection holding a named dense vector (1024, cosine) and a named sparse vector. Everything else is a Qdrant default: no tuning, no quantization and no payload indexes.

### Cited Findings
- Image: `qdrant/qdrant:latest`, ports 6333 (REST) and 6334 (gRPC) bound to `127.0.0.1`, named volume `qdrant_data`. — `docker/docker-compose.yml`
- Running server: **1.21.0**. — [LIVE] `GET /`. Client: **1.20.1**; the allowed range is `>=1.12.0,<2.0.0`. — `pip list`; `backend/requirements-core.txt`
- The client uses REST with a 5 s timeout. — `BE/database/qdrant.py:94`; `BE/core/config.py:35`
- Collection creation sets only size, distance and an empty `SparseVectorParams()`. — `BE/database/qdrant.py:119-131`
- Collections: `mother_ai_memories` and `sister_ai_memories`. — `BE/core/personas.yaml`. The loader refuses flags that point at another persona's data. — `BE/memory/loader.py:243-251`
- Point IDs are UUIDv5 of the chunk ID, or of `memory:<memory_id>`, so re-loading overwrites rather than duplicates. — `BE/database/qdrant.py:104-110`
- Upserts go in batches of 64 with `wait=True`. — `BE/database/qdrant.py:175-181, 192`
- Vectors of the wrong length and any `generated` record are refused. — `BE/database/qdrant.py:212-220, 293-301`
- Payload fields: `record_kind` (chunk/memory), `memory_id`, `category`, `chunk_id`, `conversation_id`, `segment_ids`, `speakers`, `language`, `memory_type`, `source_verified`, `source_type`, `date`, `time`, `start_time`, `end_time`, `start_timestamp`, `end_timestamp`, `topic`, `mother_turns`, `turn_count`, `text`. Memories also have `confidence`. — `BE/database/qdrant.py:225-247, 306-329`
- **No payload index exists.** The code never calls `create_payload_index`, and the live `payload_schema` is `{}` for both collections. — `BE/database/qdrant.py`; [LIVE]
- The full chunk text is stored in the payload, as well as the turns in MongoDB. — `BE/database/qdrant.py:246`
- Embedded (`:memory:`) Qdrant is protected with an `RLock` because it is not thread-safe; HTTP calls are not serialised. — `BE/database/qdrant.py:96-102`

**Live settings, same for both collections** [LIVE]

| Setting | Value |
| :--- | :--- |
| Shards / replicas | 1 / 1 |
| HNSW | `m=16`, `ef_construct=100`, `full_scan_threshold=10000` KB, `on_disk=false` |
| Optimizer | `indexing_threshold=10000` KB, `default_segment_number=0` (auto), `deleted_threshold=0.2`, `vacuum_min_vector_number=1000`, `flush_interval_sec=5` |
| WAL | 32 MB per segment, 1 closed segment kept |
| Payload on disk | true |
| Quantization | none |
| Points | mother 3,193; sister 19,077; 4 segments each |

### Inferences
- `latest` means the server version can change on any image pull. Pinning `v1.21.0` would make it repeatable.
- `delete_conversation_chunks` filters on `conversation_id` and `record_kind`, neither indexed, once per conversation during a load (`BE/database/qdrant.py:137-154`), so each delete has to check stored payloads.

### Gaps
- None material.

---

## 4. One search, step by step

### Takeaway
The query is cleaned, converted to Tamil script if it is Tanglish, and embedded once. Qdrant runs dense and sparse searches (20 candidates each) and fuses them on the server with RRF, k=2. Python then recomputes real similarities, because RRF scores show order and not strength.

### Cited Findings
**[A] Steps**
1. **Endpoint.** `GET /api/v1/memories/search`: `q`, `top_k` 1-50 (default 5), `mode` (`hybrid`, `dense`, `sparse`, `keyword`), and filters `language`, `speaker`, `memory_type`, `verified_only`, `conversation_id`, `source_type`. Asking for `generated` returns 400; a database failure returns 503. Chat calls the same function directly with `mode="hybrid"`. — `BE/api/v1/memories.py:39-109`; `BE/intelligence/chat_service.py:160-167`
2. **Clean-up.** Remove zero-width characters, apply Unicode NFC, collapse spaces. — `BE/memory/retrieval.py:29-35`
3. **Language label.** Detected by script only, so Tanglish is labelled `en`. It is reported but does not filter the search. — `BE/ingestion/text_processor.py:39-49`; `BE/memory/retrieval.py:197`
4. **Tanglish conversion** (next table). — `BE/memory/retrieval.py:209-212`
5. **Embedding.** Normally one text. If the persona has Latin-script turns and the mode is hybrid, the converted and original queries are embedded in one call. — `BE/memory/retrieval.py:213-218`
6. **Prefetch.** One dense and one sparse search, each with the filter and `limit = max(20, top_k)`. With the original text added, there are four searches. — `BE/database/qdrant.py:449-467`
7. **Fusion.** `FusionQuery(fusion=Fusion.RRF)` inside the same `query_points` call: server-side, unweighted, returning `top_k` with payload and vectors. — `BE/database/qdrant.py:460-472`
8. **Optional reranker.** A hook exists; `from_settings` passes none, so it is unused. — `BE/memory/retrieval.py:231-232`; `BE/memory/memory_manager.py:150-164`
9. **Real similarities.** Python computes dense cosine and sparse dot product from the returned vectors; with two query versions it takes the best of each. — `BE/memory/retrieval.py:139-167, 262-267`
10. **Weak-result filter.** A hit is dropped only if dense < 0.25 **and** sparse < 0.15. — `BE/memory/retrieval.py:268-269`; `BE/core/config.py:49-50`
11. **Relevance flag.** `relevant=true` if any remaining hit reaches dense >= 0.54 **or** sparse >= 0.27. Weak hits are still returned with `relevant=false`. Code defaults are 0.0 (check off); `.env.example:48-49` has 0.54 and 0.27. — `BE/memory/retrieval.py:271-275, 401`; `BE/core/config.py:52-55`
12. **Turn lookup.** All needed turns are fetched from MongoDB in one batch and attached with a citation. — `BE/memory/retrieval.py:291-351`
13. **Confidence.** `base x (0.5 + 0.5 x max(dense, sparse))`, where base is 1.0 verified, 0.75 derived, 0.5 uncertain, capped by any recorded confidence. — `BE/memory/retrieval.py:100-107, 353-364`

- Every search carries `must_not memory_type = generated`, a second barrier after the refusal at write time. — `BE/database/qdrant.py:351-356, 408`
- `dense` and `sparse`/`keyword` modes run one search without fusion and apply the cutoffs to Qdrant's own score. They use only the converted query. — `BE/database/qdrant.py:473-492`; `BE/memory/retrieval.py:213, 249-258`

**[A] Tanglish converter** (`BE/memory/tanglish.py`; no model, no network)

| Step | Rule | Lines |
| :--- | :--- | :--- |
| Is it Tanglish? | Latin words, of which under 15% are in a list of common English words | 49-54, 116-121 |
| Word list | All Tamil words in this persona's MongoDB turns, built on the first Tanglish search, cleared after a load | 127-141; `memory_manager.py:93-104, 289` |
| Latin sound key | `th`→t, `zh`→l, `ch`→s, `ee`→i, `b`→p, `g`→k and so on; repeated letters collapsed | 30-37, 57-61 |
| Tamil sound key | Letter to Latin sound, inherent "a" added, ற்ற read as த்த | 14-27, 64-76 |
| Candidates | Same consonant skeleton (vowels removed, leading vowel marked) | 101-104, 158 |
| Accept | Edit distance up to 1 for keys under 6 letters, otherwise up to 2 | 155-161 |
| Rank | Distance, then long-vowel/dental detail, then most frequent word | 162-164 |
| "-um" ending | Retry without it for words over 5 letters | 143-149 |
| No match | The word stays as typed | 167-180 |
| Search original too? | Yes if at least 1% of turns are Latin-only | 40, 136 |

Worked example [TEST], run on the converter with a six-word invented word list:

| Typed | Latin key | Tamil word | Tamil key | Shared skeleton |
| :--- | :--- | :--- | :--- | :--- |
| `saptiya` | `saptiya` | சாப்பிட்டியா | `sapitiya` | `spty` |
| `eppadi` | `epati` | எப்படி | `epati` | `_pt` |
| `velai` | `velai` | வேலை | `velai` | `vl` |
| `thookam` | `tukam` | தூக்கம் | `tukam` | `tkm` |

`velai eppadi iruku` became `வேலை எப்படி இருக்க`. `office velai` became `office வேலை`. `how is your work` was left alone.

**[B] RRF**
- Qdrant: `score(d) = Σ 1 / (k + r)`, with rank `r` starting at 0 and **k = 2** by default. A custom k needs v1.16+, weights v1.17+. — [Hybrid queries docs](https://qdrant.tech/documentation/concepts/hybrid-queries/); [RRF source](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/common/reciprocal_rank_fusion.rs)
- Input scores are ignored; only order counts, and ties are not broken. — [RRF source](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/common/reciprocal_rank_fusion.rs)
- The original paper used k = 60, called it near-optimal in pilot tests but "not critical", and explained that k reduces the effect of high ranks from outlier systems. — [Cormack et al. 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)

### Inferences
**RRF by hand, with k = 2 and two searches:**

| Chunk | Dense rank (from 0) | Sparse rank | Score |
| :--- | :--- | :--- | :--- |
| P | 0 | 0 | 1/2 + 1/2 = 1.000 |
| Q | 2 | 1 | 1/4 + 1/3 = 0.583 |
| R | 0 | not in top 20 | 1/2 = 0.500 |

- The maximum is 1.0 with two searches and 2.0 with four, so sister's and mother's `score` values are not comparable. The `score` field is a rank score, not a similarity; `confidence` is the similarity-based one.
- k = 2 rewards first place strongly: rank 0 is worth 0.50 and rank 19 is worth 1/21 = 0.048, about 10 times less. With k = 60 the ratio would be (1/60)/(1/79) = 1.3.
- An off-topic query still gets a high RRF score, since something is always ranked first. This is why step 9 is needed.
- The cutoffs run after the cut to `top_k`, so dropped hits are not replaced by candidates ranked lower.

### Gaps
- `memory/handoff.md` gives about 0.75 s per search for mother and 0.92 s median (2.4 s worst) for sister. I ran no searches, so there is no breakdown by step.

---

## 5. How search quality is measured

### Takeaway
`evaluate.py` compares hybrid, dense and keyword search on the same questions, using Recall@5, MRR and abstention rate. Its "Recall@5" is really a hit rate: did at least one right result appear in the top 5?

### Cited Findings
- Question fields: query, language group (`ta`, `en`, `ta-en`, `unanswerable`, `never_happened`, `smalltalk`), `answerable`, expected conversation IDs, expected segment IDs, optional filters. — `BE/memory/evaluate.py:26-37`
- A result is right if its conversation is expected **or** any of its segments is. — `BE/memory/evaluate.py:856-865`
- Recall@5 = answerable questions with a right result / all answerable questions. MRR = mean of 1 / rank of the first right result, 0 if none. — `BE/memory/evaluate.py:948-964, 990-994`
- If the search says `relevant=false`, an answerable question counts as a miss, so results include the cutoffs. — `BE/memory/evaluate.py:953-955`
- Abstention rate = unanswerable questions with `relevant=false` / all unanswerable. — `BE/memory/evaluate.py:965-970, 997-1001`
- The report also splits by language and states whether hybrid beats the other two modes. — `BE/memory/evaluate.py:974-1015`
- `--synthetic` runs an invented corpus fully in memory. — `BE/memory/evaluate.py:1030-1034, 1085, 1118-1125`
- Project results (hybrid, held-back questions, reported in `memory/handoff.md`, not re-run):

| Mother | Without cutoffs | With cutoffs |
| :--- | :--- | :--- |
| Tamil | 0.92 | 0.88 |
| Tanglish | 0.88 (0.16 before the converter) | 0.76 |
| English | 0.62 | 0.46 |

Sister, with cutoffs: Tamil 1.0, Tanglish calls 0.71, WhatsApp 0.80, English 0.29.

### Inferences
- Matching any chunk of the right conversation counts, so a long conversation gives easy hits.
- The key is always named `recall_at_5`, even with another `--top-k` (`evaluate.py:991, 1072`).
- There is no `--persona` flag. Testing sister needs `--mongodb-db` and `--collection` (`evaluate.py:1026-1077`).

### Gaps
- Groups are small (8-20 questions for sister, per the handoff), so differences of a few points are not reliable.

---

## 6. How BGE-M3 works inside

### Takeaway
BGE-M3 is a 24-layer multilingual transformer that reads text once and gives three representations: one vector for meaning (dense), a weight per token (sparse), and one vector per token (multi-vector). This project uses the first two.

### Cited Findings
**[B] Shape**
- Based on XLM-RoBERTa-large, with positions extended to 8192 and further pre-trained with RetroMAE. — [Paper, App. B.1](https://arxiv.org/html/2402.03216)
- 24 layers, hidden size 1024, 16 attention heads, feed-forward 4096, vocabulary 250,002, 8,194 position slots. — [Model config](https://huggingface.co/BAAI/bge-m3/blob/main/config.json)
- XLM-R large has about 550M parameters. — [XLM-R paper](https://arxiv.org/pdf/1911.02116)
- Queries need no instruction prefix; MIT licence. The authors recommend hybrid search followed by a reranker. — [Model card](https://huggingface.co/BAAI/bge-m3)

**[B] The three outputs**, where `H` is the last hidden layer — [Paper, section 3.2](https://arxiv.org/html/2402.03216)

| Output | How it is made | Score | Used here? |
| :--- | :--- | :--- | :--- |
| Dense | `e = norm(H[0])`, the vector of the first token (CLS) | `⟨e_p, e_q⟩` | Yes |
| Sparse | `w_t = ReLU(W_lex^T · H[i])`; a repeated token keeps its largest weight | `Σ_{t in both} w_q,t × w_p,t` | Yes, then L2-normalised by the project |
| Multi-vector | `E = norm(W_mul^T · H)`, one vector per token | `(1/N) Σ_i max_j E_q[i]·E_p[j]` | No (`embeddings.py:615`) |

- **How a token gets its weight:** each token's 1024-number contextual vector passes through one small learned layer that gives a single number; ReLU turns negatives into 0. So the weight depends on the whole sentence, unlike BM25's word counts. — [Paper](https://arxiv.org/html/2402.03216); [LIB] `finetune/embedder/encoder_only/m3/modeling.py:128`
- The library drops CLS, EOS, PAD and UNK, and keeps the maximum for repeated tokens. — [LIB] `m3.py:354-369`
- Sparse weights cost almost nothing extra when the dense vector is computed. — [Model card](https://huggingface.co/BAAI/bge-m3)

**[B] Training** — [Paper, sections 3.1-3.4 and App. B](https://arxiv.org/html/2402.03216)
1. RetroMAE pre-training on 184M texts in 105 languages.
2. Contrastive training of the **dense** output only, on 1.2B unlabelled text pairs (194 languages, 2,655 cross-lingual pairings, including the NLLB and CCMatrix translation data).
3. Fine-tuning of all three outputs on labelled data (about 1.1M English, 386.6K Chinese, 88.9K multilingual pairs) plus 41.4K synthetic long-document examples, with hard negatives.

- Each output is trained with InfoNCE: raise the right passage's score against wrong ones.
- **Self-knowledge distillation:** the combined score `s = 1·dense + 0.3·sparse + 1·multi` usually ranks better than any single output, so it acts as teacher. Each output learns to imitate its ranking: `L' = -p(s_combined) · log p(s_output)`. The final loss is `(L + L') / 2`.
- Effect on MIRACL (nDCG@10): sparse 36.7 → 53.9, dense 68.7 → 69.2, multi-vector 69.3 → 70.5.
- Batches group texts of similar length to reduce padding.

**[B] Published quality** (nDCG@10; MKQA is Recall@100) — [Paper, tables 1-3](https://arxiv.org/html/2402.03216)

| Test | Dense | Sparse | Dense+Sparse | All three |
| :--- | :--- | :--- | :--- | :--- |
| MIRACL (same language) | 69.2 | 53.9 | 70.4 | 71.5 |
| MKQA (cross-language) | 75.1 | 45.3 | 75.3 | 75.5 |
| MLDR (long documents) | 52.5 | 62.2 | 64.8 | 65.0 |

- The paper combines dense and sparse as a **weighted score sum** (1 and 0.3 on MIRACL; 0.2 and 0.8 on MLDR), not RRF.

**[B] Tamil coverage**
- XLM-R's training data (CC-100): Tamil 595M tokens, 12.2 GiB; **Tamil Romanized 36M tokens, 0.3 GiB**; English 55,608M tokens, 300.8 GiB. — [XLM-R paper, table 6](https://ar5iv.labs.arxiv.org/html/1911.02116)
- The HTML version of the BGE-M3 paper never uses the word "Tamil". — text search of [the paper](https://arxiv.org/html/2402.03216)

**[TEST] Why romanised Tamil fails: real tokenizer output**, from the public [tokenizer.json](https://huggingface.co/BAAI/bge-m3/blob/main/tokenizer.json) (Unigram, 250,002 pieces, 2,628 containing Tamil letters). `▁` marks a word start.

| Text | Tokens (IDs) |
| :--- | :--- |
| `வேலை` | `▁வேலை` (33988) |
| `velai` | `▁vel` (1518), `ai` (508) |
| `சாப்பிட்டியா` | `▁சாப்பிட்ட` (194525), `ி` (5414), `யா` (6490) |
| `saptiya` | `▁sap` (14331), `tiya` (36164) |
| `saapittiya` | `▁saa` (5774), `pit` (6295), `tiya` (36164) |
| `எப்படி இருக்க` | `▁எப்படி` (29947), `▁இருக்க` (36725) |
| `epdi iruka` | `▁e` (28), `p` (254), `di` (428), `▁ir` (193), `uka` (8654) |
| `eppadi irukka` | `▁eppadi` (231340), `▁ir` (193), `ukka` (30055) |
| `interview` | `▁interview` (33683) |
| `இன்டர்வியூ` | `▁இன்`, `டர்`, `வி`, `யூ` (4 other IDs) |

Shared token IDs between each Tamil word and its Latin spelling: **none**.

### Inferences
**Why Tanglish fails, output by output:**
1. **Sparse: exactly zero.** The score adds only tokens present on both sides. No shared IDs means a score of 0, however good the model is. Only borrowed words, names or digits typed in the same script can match.
2. **Dense: weak.** Latin pieces such as `sap` and `ai` are shared with many languages, so their meaning must come from context. Romanised Tamil was about 6% of the Tamil training tokens (36 / 595).
3. **Spelling varies.** `saptiya` and `saapittiya` share only one piece, so Tanglish does not even match itself reliably. The converter helps by mapping spellings to one Tamil form.
4. The handoff figure (Recall@5 0.16 → 0.88 for mother after conversion) agrees with this.

- **English questions about Tamil text depend on dense alone**, for the same zero-overlap reason. That fits English having the lowest recall here.
- The library's "8192" means 8,192 usable tokens; the 8,194 slots include two reserved by the RoBERTa numbering.

### Gaps
- No published BGE-M3 score for Tamil or romanised Tamil retrieval was found, in the paper or in one web search. Similar problems are reported for other romanised or code-mixed languages, but I did not verify those papers.
- The training temperature value was not found.

---

## 7. How Qdrant works inside

### Takeaway
A collection is a set of independent segments, each with its own vectors, indexes and payload. Large segments get an HNSW graph for approximate dense search; small ones are scanned exactly. Sparse search is always exact.

### Cited Findings
**[B] Storage**
- Each segment has its own vector storage, payload storage, indexes and ID mapping. At least one must be appendable (accept new points); the others allow only reads and deletes. — [Storage docs](https://qdrant.tech/documentation/concepts/storage/)
- Writes have two stages: append to the write-ahead log (WAL), then apply to segments. After a crash the WAL is replayed, and per-point versions prevent applying old changes. — [Storage docs](https://qdrant.tech/documentation/concepts/storage/)
- Vectors live in memory-mapped files; by default they are preloaded into the disk cache. Payloads are read from disk unless a field is indexed. — [Storage docs](https://qdrant.tech/documentation/concepts/storage/)
- Cosine is a dot product over normalised vectors; Qdrant normalises on upload. — [Collections docs](https://qdrant.tech/documentation/concepts/collections/)

**[B] Optimizers** (background jobs that rebuild segments) — [Optimizer docs](https://qdrant.tech/documentation/concepts/optimizer/)

| Optimizer | Trigger |
| :--- | :--- |
| Vacuum | Over 20% deleted, in a segment with at least 1,000 vectors |
| Merge | More segments than the target number |
| Indexing | A segment's vectors reach `indexing_threshold` (10,000 KB) |

- Automatic target: CPU count / 2, kept between 2 and 8. — [config.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/shard/src/optimizers/config.rs)
- The indexing check is **per segment and per named vector**: `size_in_bytes >= threshold_kb × 1024`. — [indexing_optimizer.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/shard/src/optimizers/indexing_optimizer.rs)

**[B] HNSW** (Hierarchical Navigable Small World)
- A stack of graphs. Each point gets a random top layer with exponentially falling probability; search time grows roughly with the logarithm of the point count. — [HNSW paper](https://arxiv.org/abs/1603.09320)
- Layer choice: `floor(-ln(random) × mL)`, with `mL = 1/ln(M)`. Search walks greedily through the upper layers with `ef = 1`, then keeps `ef` candidates on layer 0. — [HNSW paper](https://arxiv.org/pdf/1603.09320)

| Setting | Meaning | Value here |
| :--- | :--- | :--- |
| `m` | Links per point on upper layers | 16 |
| `m0` | Links on layer 0 (`m × 2`) | 32 |
| `ef_construct` | Candidates kept while building | 100 |
| `ef` (search) | Candidates kept while searching; defaults to `ef_construct` | 100, not set by the project |
| `full_scan_threshold` | Below this size, scan instead of using the graph | 10,000 KB |

Sources: [HNSW config source](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/hnsw_index/config.rs); [Indexing docs](https://qdrant.tech/documentation/concepts/indexing/); values [LIVE]

- **Filterable HNSW:** Qdrant adds extra links based on indexed payload values so that filtered searches stay connected. Payload indexes must exist before the graph is built. — [Indexing docs](https://qdrant.tech/documentation/concepts/indexing/)
- **ACORN** (v1.16+, optional) also looks at neighbours of neighbours when a filter removes direct ones. — [Indexing docs](https://qdrant.tech/documentation/concepts/indexing/)

**[B] Sparse index**
- An inverted index: for each token ID, a list of points containing it and their weights. Scoring is a dot product, and the index is exact. — [Indexing docs](https://qdrant.tech/documentation/concepts/indexing/)
- It works through point IDs in blocks of 10,000 and skips parts of the longest list that cannot reach the current top results. — [search_context.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/sparse/src/index/search_context.rs)
- With a filter, if fewer than 5,000 points can match in the segment, it scores the matching points directly. — [sparse search.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/sparse_index/sparse_vector_index/read_view/search.rs); constant in [types.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/types.rs)
- An optional IDF modifier lowers the weight of common tokens. — [Indexing docs](https://qdrant.tech/documentation/concepts/indexing/). This project does not enable it. — `BE/database/qdrant.py:129`

### Inferences
None beyond section 8.

### Gaps
- The meaning of every on-disk file was not researched.

---

## 8. Which thresholds matter at 3,193 and 19,077 points?

### Takeaway
**Mother is searched by exact scan: no HNSW graph exists. Sister is mixed: three of her four segments (17,600 points, 92%) have a graph, and one (1,477 points) is scanned.** The segment layout is observed; which path a query takes is inferred from source code.

### Cited Findings
**Segments** [LIVE] (`/telemetry`)

| Collection | Points in segment | Dense size | Dense index | Sparse index |
| :--- | :--- | :--- | :--- | :--- |
| mother | 798 | 3,192 KB | plain (scan) | MutableRam |
| mother | 798 | 3,192 KB | plain | MutableRam |
| mother | 798 | 3,192 KB | plain | MutableRam |
| mother | 799 | 3,196 KB | plain | MutableRam |
| sister | 1,477 | 5,908 KB | plain | MutableRam |
| sister | 2,557 | 10,228 KB | **HNSW** | ImmutableRam |
| sister | 5,040 | 20,160 KB | **HNSW** | ImmutableRam |
| sister | 10,003 | 40,012 KB | **HNSW** | ImmutableRam |

(Dense size is computed as points × 4 KB.)

- Qdrant sees 8 CPU cores and has 4 segments per collection. — [LIVE]
- `indexed_vectors_count` is 3,193 for mother and 36,677 for sister. — [LIVE]
- The full-scan threshold is converted to a vector count: `threshold_kb × 1024 / average vector size`. — [hnsw.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/hnsw_index/hnsw.rs)
- With a filter, an HNSW segment scans if the maximum possible matches are below that count, uses the graph if the minimum is above it, and otherwise samples up to 1,000 points to decide. — [dispatch.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/hnsw_index/hnsw/read_view/dispatch.rs); [sample_estimation.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/sample_estimation.rs)
- A field without an index has an unknown match count: minimum 0, maximum = all points. `must_not` reverses the range, giving the same 0 to all. — [field_index/mod.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/field_index/mod.rs); [query_estimator.rs](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/index/query_estimator.rs)

### Inferences
**Arithmetic**
1. One dense vector: 1024 numbers × 4 bytes = 4,096 bytes = 4 KB.
2. Both thresholds in vectors: 10,000 KB / 4 KB = **2,500 vectors in one segment**. (Docs say 1 KB = 1 vector of size 256; a 1024 vector is 4 of those, which agrees.)
3. Target segments: 8 cores / 2 = 4, matching the 4 observed.
4. Mother in total: 3,193 × 4 KB = 12,772 KB, which is over 10,000 KB. But the limit applies per segment: 3,193 / 4 = 798 points = 3,192 KB, so no graph is built. **Judging by the whole collection gives the wrong answer.**
5. Sister in total: 76,308 KB. Split evenly, 4,769 points per segment would all be indexed; in fact three segments passed 2,500 and one did not.
6. Check against the live counter: it counts sparse and dense together. Mother: 3,193 sparse + 0 dense = 3,193. Sister: 19,077 sparse + 17,600 dense = 36,677. Both match exactly.

**Path taken by a normal search.** The app always sends `must_not memory_type = generated`, and that field has no index, so the match estimate is always 0 to all.

| Segment | Dense path | Sparse path (limit 5,000) |
| :--- | :--- | :--- |
| mother, all four | Exact scan | Direct scoring (798 < 5,000) |
| sister 1,477 | Exact scan | Direct scoring |
| sister 2,557 | Sampling, then graph (about 215 samples) | Direct scoring (2,557 < 5,000) |
| sister 5,040 | Sampling, then graph (about 5 samples) | Inverted index walk |
| sister 10,003 | Sampling, then graph (about 2 samples) | Inverted index walk |

The sample counts come from running Qdrant's published formula with every sampled point passing.

**What this means**
- Mother's dense results are exact, so missed answers come from embeddings, wording, chunking or cutoffs, never from HNSW.
- Sister's dense results are approximate, but `ef = 100` with only 20 results requested makes large HNSW losses unlikely. This is testable with `exact=true`.
- Mother would get a graph once a segment passes 2,500 points: roughly 10,000 points at 4 even segments. The first segment could pass earlier if they grow unevenly.
- The layout depends on the machine and load history: another CPU count or a re-load can change the split.
- A keyword payload index on `memory_type` (and `conversation_id`) would give exact estimates, avoid reading payloads from disk for this filter and speed up deletes. It should be created before loading. The gain was not measured, and at about 0.75-0.92 s per search the model on CPU is probably the larger cost.

### Gaps
- Telemetry showed no search counters (the container had restarted minutes earlier), so the paths above are not confirmed by observation.

---

## 9. Repo docs against the code

### Takeaway
The docs are broadly right. The differences below matter for a detailed document.

### Cited Findings

| Statement | What the code does |
| :--- | :--- |
| Overlap is "1-2 turns" (`docs/phase-2-memory-rag.md:38`) | Default is exactly 2, or 0 after a session break (`config.py:46`, `chunking.py:288-291`) |
| "3-8 turns" (`:37`) | Typically 7. Conversations with 1 or 2 turns also become a chunk (`chunking.py:239-240, 266`) |
| Diagram: MongoDB → chunking (`:13`) | During a load, chunks are built from the JSONL records in memory; MongoDB is read back only if no segments are passed (`memory_manager.py:186-190, 314-319`) |
| Diagram: metadata filtering after hybrid search (`:21`) | Filters run inside each Qdrant prefetch, before fusion (`qdrant.py:462-467`) |
| Diagram: "Optional Reranker" (`:21`) | Hook only; nothing is connected (`memory_manager.py:150-164`) |
| Diagram: "Fetch Full Verified Turns" (`:22`) | Unverified turns are also fetched unless `verified_only=true` (`retrieval.py:304-306`) |
| "Recall@5" (`:95`) | Hit rate at `top_k` (`evaluate.py:948-964`) |
| "3-8 turn" chunks and BGE-M3's 8192-token context, if quoted together | Input is cut at 512 tokens ([LIB] `m3.py:67-68`) |

### Inferences
- The last row is a trap for the final document: the model supports 8192 tokens, but this project uses at most 512.

### Gaps
- `.env` was not opened. Settings "in use" come from `memory/project-summary.md`, `.env.example` and `config.py`.
