# Speech-to-text (STT / ASR) in the Mother AI stack

Conventions used in these notes
- **[A] = what this code does**, read from source on branch `feat/chat-ui` (HEAD `608f24d`). References are `file:line`, or `NB02 c7:L51` = `notebooks/02_batch_transcription.ipynb`, cell index 7 (0-based, markdown cells counted), line 51 of that cell. NB01 = `notebooks/01_pilot_diarization_dual_asr_kaggle.ipynb`.
- **[B] = how the technology works**, from papers, model cards, or upstream source, with URLs.
- Nothing was run. `.env`, `data/` and `models/` were not opened, so statements about the *active* `.env` rely on the repo's memory docs and are marked as such.

---

## 1. What are the two STT paths and how do they differ?

### Takeaway
The offline path turns recorded calls into evidence, using pyannote 3.1 diarization and AI4Bharat's Tamil IndicConformer on Kaggle, followed by a human review step. The live path turns one microphone clip into a chat message, using faster-whisper or a remote HTTP server. They share no model and no ASR code. The offline path has run at scale; the live path currently has no working recogniser.

### Cited Findings [A]

| | 1. Offline batch | 2. Live microphone |
|---|---|---|
| Entry point | `python -m app.ingestion.audio_processor`, then NB02 on Kaggle | `POST /api/v1/chat/voice` (`backend/app/api/v1/voice.py:345`) |
| Input | Call MP3 (also wav/m4a/opus/ogg/flac/aac, `ingestion/inventory.py:19`) | Browser `MediaRecorder` blob (`frontend/src/app/core/voice-recorder.ts:29`) |
| Audio handed to the model | 16 kHz mono 16-bit PCM WAV, one clip per diarized turn | 16 kHz mono 16-bit PCM WAV, whole recording |
| Who spoke | pyannote, `num_speakers=2`, then a human names the speakers | Not needed; assumed to be the user |
| ASR model | `ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large`, RNN-T decoder, `language_id='ta'` | faster-whisper `medium`, CPU, `int8` **or** remote HTTP **or** a fixed-sentence fallback |
| Whisper used? | Pilot only (`large-v3`), as a comparison | Yes, if installed |
| VAD | None separate; pyannote segmentation decides what is speech | None (`vad_filter` not passed; library default is off) |
| Human check | Audio Validator, before anything is exported | None |
| Output | JSONL rows → `speaker_segments.jsonl`, `conversations.jsonl` | `TranscriptionResult` → responder → TTS → `VoiceChatResponse` |
| Stored as memory? | Yes, after review | No route from `/chat/voice` to the curated files or the ASR JSONL |
| Hardware | Kaggle `GPU T4 x2` | Local CPU, or a remote server that does not exist in this repo |

### Inferences
- A Tamil-specialised model is used where accuracy matters most (permanent evidence); a general multilingual model is configured where language is unpredictable (live chat). The code does not state this as a reason.
- Because the models differ, accuracy measured on one path says nothing about the other.

### Gaps
- No measured WER/CER for either path is recorded in the repo (see section 6).

---

## 2. Offline path: what does each stage take in and write out?

### Takeaway
Five stages: normalise locally → select and stage → diarize → transcribe each turn → review and export. Every machine transcript stays in a draft field (`indic_text` / `whisper_text`); only a review action fills `text_original`, and only reviewed rows are exported.

### Cited Findings [A]

**Stage 0 — inventory (optional), `backend/app/ingestion/inventory.py`**
- Read-only. SHA-256 per file, exact-duplicate detection (`:23-31`, `:123-129`), `ffprobe` metadata: duration, codec, sample rate, channels, bit rate (`:34-74`). Writes `inventory.json` and `inventory_summary.json` (`:192-195`).

**Stage 1 — normalise, `backend/app/ingestion/audio_processor.py`**
- FFmpeg command: `ffmpeg -n|-y -i src -ac 1 -ar 16000 -c:a pcm_s16le dst` (`:36-48`). Existing outputs are skipped unless `--overwrite` (`:33-34`). No denoise, loudness, or filter step.
- Quality metrics from raw samples: duration, `peak_dbfs`, `rms_dbfs`, `clipping_ratio` (samples with |s| ≥ 32760) (`:60-117`). Flags: `very_quiet` if RMS < −35 dBFS; `high_clipping` if ratio > 0.005 (`:109-116`).
- Outputs `normalization_report.json`, `audio_quality.json` (`:243-248`). `--pilot-minutes N` copies an unflagged-first subset to `pilot_audio/` (`:120-163`, `:250-256`).
- Rate and channel defaults come from `config.py:64-65`.

**Stage 2 — stage the upload, `backend/app/ingestion/subset_selector.py`**
- Modes `all` and `mixed`. `mixed` = every unflagged call ≥ 15 min plus 110 shorter calls spread over months, seed 42 (`:3-9`, `:109-153`). Hardlinks by default; optional size-limited part folders (`:165-232`).
- Writes `persona.json` = `{"persona": ...}` next to the WAVs (`:30`, `:228`). NB02 refuses to run if that persona differs from `PERSONA_ID`, and uses only matching folders (NB02 c3:L47-51).

**Stage 3 — diarization (NB02 c7, `/tmp/batch_stage1_diarize.py`)**
- Environment A: Python 3.11, `pyannote.audio==3.3.2`, `torch==2.5.1`, `torchaudio==2.5.1`, `numpy==1.26.4`, `speechbrain==1.0.2` (NB02 c6:L7-21).
- Loads `pyannote/speaker-diarization-3.1` with the gated-model `HF_TOKEN`, moved to GPU (L51-55). Input is an in-memory mono float32 waveform; a hard assert requires 16 kHz (L112-115). Called with `num_speakers=2` (L120-123; NB02 c3:L16).
- No clustering/segmentation hyperparameter is overridden, so the published pipeline defaults apply.
- Post-processing: drop turns < 0.35 s (L127-131) → merge neighbouring same-speaker turns with gap ≤ 0.40 s (L59-66) → set `overlapping=true` when the *other* speaker overlaps by > 0.05 s (L69-84). Times rounded to 0.01 s. Values at NB02 c3:L24-26.
- The drop happens **before** the merge, so a short fragment between two turns is lost rather than joined.
- One JSON object per turn (L141-157):

```json
{"conversation_id":"batch_conv_0001","segment_id":"batch_conv_0001_seg_0001",
 "source_file":"<call>.wav","speaker_raw":"SPEAKER_00","speaker":"",
 "start":1.25,"end":5.8,"duration_sec":4.55,"overlapping":false,
 "detected_language":"unknown","asr_model_used":"indic",
 "whisper_text":"","indic_text":"","text_original":"","verified":false}
```

- Checkpoint `batch_progress.json` after every file: `completed{file: {conversation_id, segments, duration_sec, overlapping_segments}}`, `next_conv_index` (L163-170).

**Stage 4 — Tamil ASR (NB02 c8, `/tmp/batch_stage2_indic.py`)**
- Environment B: Python 3.10, `torch==2.2.2`, `transformers==4.40.2`, AI4Bharat's NeMo fork pinned to commit `8dce88cf8e94963e2033c3137f7b9993b51db88a` (NB02 c6:L26-43). Two environments because the Torch pins conflict (NB01 c0:L8).
- Finds the first `.nemo` file in the repo, `ASRModel.restore_from`, `freeze()`, then `model.cur_decoder = 'rnnt'` (L38-43; NB02 c3:L17-19). No model revision is pinned on Hugging Face for either model.
- Cuts each turn at exact `start`/`end` with **no padding** (L128). Clips under 1,600 samples (0.1 s) are skipped and keep empty text (L129-131).
- Batching: sorts by length, up to 8 clips, and clips × longest ≤ 160 s (L72-102). On a CUDA out-of-memory error it retries one clip at a time (L76-85). The first multi-clip batch is also transcribed singly and the number of identical results is *printed*, not enforced (L141-144).
- Call: `model.transcribe(paths, batch_size=len(paths), language_id='ta', verbose=False)` (L78). No beam-search, language-model, or decoding config is set, so checkpoint defaults apply.
- Writes `indic_text`, and `detected_language` from the *script* of the output (Tamil block U+0B80–0BFF vs a–z): `ta`, `en`, `ta-en`, `unknown` (L53-62, L145-148). This is not acoustic language ID.
- Atomically rewrites the JSONL every 200 turns (L65-69, L114, L151). Resume = any row with empty `indic_text` (L22), so rows that legitimately produced no text are retried each run.

**Orchestration (NB02 c9)**
- One worker process per GPU. Files (Stage 3) and turns grouped by recording (Stage 4) are assigned longest-first to the least-loaded GPU (L75-82, L187-216). Conversation IDs are allotted before the split (L189).
- Each GPU writes to `transcripts_<persona>/shards/`; `merge_shards()` keeps finished work even when one GPU fails (L49-72, L146).
- `batch_metrics.jsonl` records timings and real-time factors (L238-259). No WER or confidence is computed or saved.

**Pilot notebooks (NB01 Kaggle / Colab)**
- Same diarization, then **both** ASR models on identical turns.
- `faster-whisper==1.1.1`, `ctranslate2==4.5.0` (NB01 c5:L11-23); model `large-v3` (c3:L12); `float16` on GPU compute capability ≥ 7, else `float32`; `int8` on CPU (c6:L27-31).
- Decoding: `transcribe(clip, beam_size=5, vad_filter=False)`; language auto-detected **per turn**; everything else is library default (c6:L97).
- IndicConformer runs one clip at a time, RNN-T, `language_id='ta'` (c7:L27, L56).
- Pilot rows have no `overlapping`, `duration_sec` or `asr_model_used`; `detected_language` is Whisper's guess (c6:L101-114).
- Last cell scores both with `jiwer` WER/CER against rows that are verified and have `text_original`, without text normalisation (c9).
- Apart from paths, mounts, and secret handling, the Colab and Kaggle pilot code is the same (diffed).

### Inferences
- `num_speakers=2` forces exactly two clusters. A third person on speakerphone is folded into one of the two labels, and voicemail or one-sided calls may be split artificially.
- `language_id='ta'` with a Tamil-only checkpoint means English words are likely written in Tamil script. That fits the project's separate need for "Tanglish" conversion in search, but the repo does not document it as the cause.
- Hard cuts without padding risk clipping first/last phonemes, and overlapped turns contain both voices: diarization labels time, it does not separate sources.

### Gaps
- Exact Hugging Face revisions used on Kaggle are not recorded.
- Which persona/part each past run used cannot be read from the notebook; it holds only the last-saved settings.

---

## 3. How does a raw speaker label become a person, and machine text become curated text?

### Takeaway
A person confirms, per recording, which of `SPEAKER_00`/`SPEAKER_01` is whom, helped by a voice-pitch guess. Then each turn is accepted, edited, or rejected. "Verified" records that somebody accepted a row; it does not prove the text was corrected or even played.

### Cited Findings [A] — `tools/audio_validator/app.py`
- Local FastAPI app, `127.0.0.1:8010` by default (`:1313-1314`); reads the ASR JSONL and normalised WAVs, and serves clips cut on demand with an LRU cache (`:221-243`, `:339-376`, `:1171-1195`).
- **The ASR file is never modified.** Reviews go to `*_verified.jsonl` (`:469-476`); on reopening they are laid over the ASR rows, matched on `segment_id` + `source_file`/`start`/`end` (`:489-517`). If reviewed rows no longer match, a timestamped `.bak` is made before the first save (`:510-516`, `:591-597`).
- **Step 1, speakers.** For each raw label: up to 6 best sample turns (non-overlapping, has text, near 3.2 s, `:378-390`), first 8 s of each, pitch by windowed autocorrelation on 40 ms frames / 20 ms hop, 75–400 Hz, voiced if peak > 0.5 (`:274-310`, `:767-782`). Median needs ≥ 40 voiced frames (`:64`).
  - With two voices, the higher median is guessed to be the persona and the lower the counterpart; "confident" if they differ by ≥ 40 Hz and straddle 230 Hz (`:60-61`, `:313-327`).
  - Labels: `mother`/`son`, `sister`/`brother` (`backend/app/core/personas.yaml`; `app.py:1266-1301`).
  - Nothing is saved until confirmed, but one button confirms every "clear" guess on the page without listening (`static/index.html:267-269`, `:588`). The README warns that the limits were measured on the mother's calls only.
  - The mapping is stored per recording in `speaker_mappings.json`, and applied to all its turns except those changed by hand (`:651-678`). Labels are per file: `SPEAKER_00` in one call is unrelated to `SPEAKER_00` in the next. No voice-embedding match across calls exists; `docs/phase-4-voice-synthesis.md:85` only recommends one.
- **Step 2, text.** The edit box is pre-filled with `text_original`, else `indic_text`, else `whisper_text` (`static/index.html:391`, `:426-428`). Accept writes the box content to `text_original` and sets `verified: true`; it requires non-empty text and a speaker (`:487-494`). Reject sets `rejected: true, verified: false` (`:495-498`; `app.py:639-644`).
  - So **accepting an unedited draft makes raw ASR text the "original" text.**
  - No play event is recorded, so the data cannot show whether a clip was heard.
- **Queues:** `main` (persona voice, 5–12 s, 5–20 non-space characters/s of draft), `voice` (persona, 2.5–12 s, no overlap), `speech` (≥ 1 s, no overlap), `all` (`:46-55`, `:682-701`).
- **Bulk routes exist beyond the UI's one-by-one flow:** `POST /api/bulk-fill-drafts` copies ASR drafts into empty `text_original` without setting `verified` (`:909-932`, `:1236`); `POST /api/segments/batch` can set `verified` on up to 5,000 rows per call (`:85-86`, `:1232`). The bundled page calls neither.
- **Export, `backend/app/ingestion/transcript_exporter.py`:** keeps a row only if not rejected, `verified is True`, `text_original` non-empty, `speaker` non-empty (`:77-86`). Computes missing `overlapping` flags (`:61-74`), reads date/time from a `_YYYYMMDDHHMMSS` filename suffix (`:26`, `:89-98`), and re-derives `language` from script (`:156`).
  - `speaker_segments.jsonl`: `conversation_id, segment_id, turn_index, source_file, source_type="audio", speaker, start, end, date, time, text_original, language, overlapping, verified` (`:143-160`).
  - `conversations.jsonl`: `conversation_id, source_file, source_type, language, date, speakers, message_count, verified` (false if any non-rejected turn was skipped) (`:164-175`, `:140`).
  - `turn_index` counts skipped turns so gaps stay visible (`:135-136`). Overlapping turns **are** exported to transcripts.
  - Same recording in two files: the copy with more verified turns wins (`:47-58`). ID clashes raise an error (`:117-125`).
- **Voice clips take a stricter branch:** `backend/app/voice/dataset_exporter.py:37-51` also rejects overlaps and turns outside 2.5–12 s.
- **Final check, `dataset_validator.py`:** required fields, `end > start`, allowed language tags, verified ratio. It checks structure, not transcription accuracy (`:42-87`).

### How far to trust the curated text (repo's own records)
- `memory/handoff.md`, Known problem 3: "verified" probably does not mean checked by ear. Mother's verified count went from 122 to 16,475 in one day; sister's from 0 to about 90,000. Its advice: treat the text as mostly unchecked ASR output.
- `docs/after-verification-steps.txt:20` (28 Dec 2026): none of the 122 clips verified at that time had corrected text.

### Inferences
- The volume and timing are not compatible with listening to each clip, so some bulk action is likely; which one (batch route, script, or other) is unknown.
- Downstream, `verified: true` in MongoDB/Qdrant should be described as "accepted", not "accurate".

### Gaps
- How the bulk verification was done; the actual error rate of the curated text.

---

## 4. Live path: browser to chat, backends, limits and errors

### Takeaway
The browser records one clip, the API normalises it to 16 kHz WAV, one of three ASR backends returns text, and the text is passed to the chat engine and TTS in the same HTTP request. **It is not usable today**: no real recogniser is installed or hosted, so `auto` resolves to a fallback that returns a fixed sentence, which the UI detects and shows as an error.

### Cited Findings [A]

**Browser**
- `getUserMedia({audio: true})`, then `new MediaRecorder(stream)` with no options, so container, codec and sample rate are the browser's choice (`voice-recorder.ts:20`, `:29`). One Blob is produced on stop (`:37-48`). No streaming, no VAD, no maximum length (a seconds counter is shown only).
- Sent as multipart: `audio` (named `voice.m4a` if the MIME type contains `mp4`, else `voice.webm`), `language` (`auto|ta|en|ta-en`), `persona_id` (`chat-api.ts:98-104`). No `session_id` is sent.

**Endpoint `POST /api/v1/chat/voice` (`api/v1/voice.py:345-471`)**, in order:
1. Read upload in 64 KB chunks up to `voice_max_upload_bytes` = 26,214,400 (25 MB) (`:362`; `config.py:78`; `audio_utils.py:104-123`). nginx allows 30 MB and a 300 s read timeout (`frontend/nginx.conf`).
2. Empty body → 422 (`:366`).
3. Resolve the TTS reference clip and both backends; `asr_backend` / `tts_backend` form fields override settings (`:379-406`).
4. `_require_own_voice` can reject the request with 400 **before** ASR for a non-default persona with no reference clip on a cloning backend (`:72-83`, `:408`).
5. ASR in a worker thread (`:409-414`).
6. Responder: `placeholder` (fixed text) or `phase3` (RAG + LLM), chosen by `VOICE_CHAT_RESPONDER` (`api/deps.py:181-195`). The Phase 3 adapter passes the transcript as an ordinary `ChatRequest.message`, with `session_id=None` (`intelligence/chat_service.py:354-390`).
7. TTS, save, respond with `transcript, detected_language, asr_backend, asr_confidence, ai_text, sources, ...` (`:425-471`; `schemas/voice.py:69-91`).

**Normalisation (`voice/audio_utils.py:345-399`)**
- Allowed extensions: wav, mp3, m4a, ogg, opus, flac, webm (`:14-16`). No extension is accepted and sent to FFmpeg.
- RIFF 16-bit WAV: returned unchanged if already 16 kHz mono; otherwise averaged to mono and **linearly interpolated** in pure Python, with no anti-alias filter (`:269-302`, `:383-390`).
- Everything else, including browser WebM/MP4: temp file → FFmpeg `-ac 1 -ar 16000 -c:a pcm_s16le` (`:305-342`). FFmpeg is in the backend image (`backend/Dockerfile`). No FFmpeg timeout is set (`:327`).
- Every result is re-read by `inspect_wav_bytes`, which yields the duration (`:186-255`).

**Backends (`voice/asr.py`)**

| Name | Behaviour |
|---|---|
| `colab_http` (`:198-284`) | POSTs multipart `file` + `language_hint` to `VOICE_ASR_COLAB_URL`, timeout 60 s. Requires JSON with string `text`; optional `language`, `confidence` (default 0.9, clamped 0–1), `segments` (list). |
| `faster_whisper` (`:105-195`) | `WhisperModel("medium", device="cpu", compute_type="int8")`, `transcribe(path, language=ta\|en\|None)`. |
| `local_fallback` (`:62-102`) | Validates the audio, then returns a **hard-coded sentence** for the chosen language, confidence 0.65. Not recognition. |
| `auto` (default) | Remote URL if set → else faster-whisper if importable → else `local_fallback` (`:299-311`). |

- Selection: `VOICE_ASR_BACKEND` (default `auto`), `VOICE_ASR_MODEL_SIZE` (`medium`), `VOICE_ASR_COLAB_URL`, `VOICE_ASR_TIMEOUT_SECONDS` (60) (`config.py:69-72`). `device` and `compute_type` have no setting; the factory always uses the CPU/int8 constructor defaults (`:307-310`, `:332-335`).
- `auto` does not fall through at run time: if the remote URL is set but dead, the request fails with 503.
- `ta-en` and `auto` hints both become `language=None`, i.e. Whisper auto-detect (`:151-152`).
- Beam size, temperatures, thresholds and VAD are not set, so faster-whisper defaults apply (section 5).
- `segments` is a lazy generator, consumed inside the temp-folder block (`:154-177`).
- `language` in the result comes from the script of the text, with Whisper's own guess used only when no script is found (`:180-184`).
- **`asr_confidence` is Whisper's *language* probability, not transcript confidence** (`:185-186`). Nothing gates on it.

**Errors** (`voice.py:86-97`): too large 413; bad/undecodable format or missing FFmpeg 415; backend unavailable 503; other audio validation or unknown backend name 400; schema error 422; memory store down 503 (`:421-424`).

**Is it usable now? No.**
- `faster_whisper`, `ctranslate2` and `av` are absent from `.venv/Lib/site-packages` (checked), and from `backend/requirements-core.txt` and `requirements-docker.txt`. This agrees with `memory/handoff.md`, Known problem 4.
- No notebook hosts an `/asr` route. NB03 serves only `/health` and `/synthesize`; `docs/phase-4-step-by-step.md:193` says so too. A user would have to write that server.
- The UI recognises `asr_backend === 'local_fallback'` and shows "Speech recognition is not set up…" instead of the fake sentence (`conversation.ts:120-129`). By then the backend has already run the chat model and TTS on that fake sentence.

### Inferences (from reading the code; not tested)
- **Model reload per request.** `get_asr_backend` builds a new backend for every request (`api/deps.py:167-171`) and the Whisper model is cached only on that instance (`asr.py:119-135`). After installing faster-whisper, each voice message would load `medium` again. BGE-M3 is cached at module level; ASR is not. This should be fixed before judging speed.
- First use would also download the model inside the request; the Compose file mounts no Hugging Face cache, so a rebuilt container would download it again.
- An empty transcript (silence) reaches `ChatRequest(message="")`, which has `min_length=1` (`schemas/chat.py:46`), giving a 422 schema error in `phase3` mode rather than "I did not hear anything".
- Total latency is ASR + retrieval + LLM + TTS in sequence, within nginx's 300 s limit.
- With hosted Gemini configured (per `memory/project-summary.md`), the *transcript* of live speech leaves the computer even if ASR is local. With `colab_http`, the audio does too.

### Gaps
- Real speed of `medium` int8 on this laptop's CPU is unmeasured. Upstream publishes only a `small` CPU benchmark on a faster chip (section 5).
- Whether `VOICE_ASR_COLAB_URL` is set in the real `.env` was not checked (private file); `handoff.md` implies it is not.

---

## 5. How do the models work internally? [B]

### 5.1 Shared front end: log-mel spectrogram

#### Takeaway
Both ASR models see a picture of energy per frequency band over time, not raw samples: 25 ms windows every 10 ms.

#### Cited Findings
- Whisper: audio resampled to 16 kHz, 80-channel log-magnitude mel spectrogram, 25 ms windows, 10 ms stride, scaled to about −1…1 — [Whisper paper, §2.2](https://arxiv.org/pdf/2212.04356)
- `large-v3` uses 128 mel bins instead of 80 — [large-v3 model card](https://huggingface.co/openai/whisper-large-v3). (So the pilot's `large-v3` uses 128; the live `medium` uses 80.)
- faster-whisper: FFT 400 samples, hop 160, 30 s chunk = 480,000 samples = 3,000 frames; clamp at 1e-10, log10, limit to 8 below the peak, then `(x + 4) / 4` — [feature_extractor.py v1.1.1](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.1.1/faster_whisper/feature_extractor.py)
- AI4Bharat's NeMo fork, at the commit pinned by NB02, ships a hybrid Conformer example config with 80 mel features, 25 ms / 10 ms, 512-point FFT, Hann window, per-feature normalisation — [example YAML](https://raw.githubusercontent.com/AI4Bharat/NeMo/8dce88cf8e94963e2033c3137f7b9993b51db88a/examples/asr/conf/conformer/hybrid_transducer_ctc/conformer_hybrid_transducer_ctc_bpe.yaml)

#### Inferences
- 16 kHz sampling represents sound up to 8 kHz. Upsampling an 8 kHz call to 16 kHz satisfies the input format but leaves the upper 4–8 kHz half empty.

### 5.2 Diarization: pyannote 3.1

#### Takeaway
A small network finds who is active in overlapping 10 s windows, a second network turns each local voice into a vector, and clustering joins the local voices into two global speakers.

#### Cited Findings
- **Segmentation (`segmentation-3.0`)**: takes 10 s of 16 kHz mono; outputs, per frame, one of 7 "powerset" classes: silence, speaker 1, 2, 3, or pairs 1+2, 1+3, 2+3. Cannot diarize a full recording by itself — [model card](https://huggingface.co/pyannote/segmentation-3.0)
- Powerset classification replaces per-speaker yes/no outputs, improves results especially on overlapping speech, and removes the detection threshold — [Plaquet & Bredin, 2023](https://arxiv.org/abs/2310.13025)
- `PyanNet` architecture code: SincNet front end on the raw waveform → bidirectional LSTM → feed-forward layers → classifier; class defaults are 2 LSTM layers of 128 units — [PyanNet.py 3.3.2](https://raw.githubusercontent.com/pyannote/pyannote-audio/3.3.2/pyannote/audio/models/segmentation/PyanNet.py). (Class defaults; the 3.0 checkpoint's own sizes are not on its card.)
- **Pipeline**: slide windows (default step 10% of the window) → count active speakers per frame → one embedding per (window, local speaker) → cluster with `num_clusters=num_speakers` → rebuild a continuous timeline → labels `SPEAKER_00`, `SPEAKER_01`… — [speaker_diarization.py 3.3.2](https://raw.githubusercontent.com/pyannote/pyannote-audio/3.3.2/pyannote/audio/pipelines/speaker_diarization.py)
- **Embedding**: a wrapper around WeSpeaker's VoxCeleb ResNet34-LM, compared by cosine distance — [model card](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)
- **Clustering**: agglomerative. Embeddings are length-normalised and merged bottom-up; the tree is cut at a distance threshold. When a speaker count is given, the code looks for the cut nearest the threshold that yields that many clusters. Tiny clusters are reassigned to the nearest large one — [clustering.py 3.3.2](https://raw.githubusercontent.com/pyannote/pyannote-audio/3.3.2/pyannote/audio/pipelines/clustering.py)
- Published 3.1 settings, as seen in a **community copy** (the official file is gated): centroid linkage, threshold ≈ 0.70, min cluster size 12, overlap excluded from embeddings, `min_duration_off` 0.0 — [mirror config](https://huggingface.co/fatymatariq/speaker-diarization-3.1/raw/main/config.yaml). Medium confidence.
- 3.1 equals 3.0 with ONNX Runtime removed (pure PyTorch). Input is mono 16 kHz; it can down-mix and resample itself — [pipeline card](https://huggingface.co/pyannote/speaker-diarization-3.1)

#### Inferences
- With a 10 s window and 10% step, windows advance about 1 s, so each moment is judged roughly ten times.
- `SPEAKER_00` is only a cluster label renumbered per file. This is why the project must name speakers separately for each recording.

### 5.3 IndicConformer (offline ASR)

#### Takeaway
A Conformer encoder turns speech frames into context-aware vectors; a transducer (RNN-T) decoder walks through them emitting Tamil word pieces or "blank". Output is tied to audio frames, so it does not free-run the way Whisper can.

#### Cited Findings
- `indicconformer_stt_ta_hybrid_ctc_rnnt_large`: Conformer-Large, hybrid CTC-RNNT, 120M parameters, 17 blocks, model width 512, 16 kHz mono input, Tamil; decoder chosen by `cur_decoder`; MIT licence, gated. **The card gives no training data and no WER** — [model card](https://huggingface.co/ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large)
- **Conformer block**: half feed-forward → self-attention with relative positions → convolution module → half feed-forward → layer norm. Attention captures long-range context, convolution captures local sound patterns. The Large version (17 layers, width 512, 118.8M) matches this checkpoint's size — [Conformer paper](https://ar5iv.labs.arxiv.org/html/2005.08100)
- Fork's example config: 4× striding subsampling, 8 heads, kernel 31, one-layer prediction RNN of 640, joint 640, CTC loss weight 0.3, `greedy_batch` decoding, at most 10 symbols per frame — [example YAML](https://raw.githubusercontent.com/AI4Bharat/NeMo/8dce88cf8e94963e2033c3137f7b9993b51db88a/examples/asr/conf/conformer/hybrid_transducer_ctc/conformer_hybrid_transducer_ctc_bpe.yaml). (An example; the checkpoint's embedded config was not inspected.)
- **CTC** predicts one symbol or blank per frame, merges repeats, removes blanks, and treats outputs as independent given the audio — [Distill, CTC](https://distill.pub/2017/ctc/)
- **RNN-T** adds a prediction network fed with the text so far and a joint network combining it with the audio, so it models output-to-output dependence and allows several symbols per frame — [Graves, 2012](https://ar5iv.labs.arxiv.org/html/1211.3711)
- **Greedy loop**: at each frame take the best symbol; if blank, go to the next frame with state unchanged; otherwise append it, update the state, and try again up to `max_symbols` — [rnnt_greedy_decoding.py, pinned commit](https://raw.githubusercontent.com/AI4Bharat/NeMo/8dce88cf8e94963e2033c3137f7b9993b51db88a/nemo/collections/asr/parts/submodules/rnnt_greedy_decoding.py)
- `language_id` is passed to the joint network (RNN-T) or the CTC decoder when the model uses "multisoftmax" — same file and [hybrid_rnnt_ctc_models.py](https://raw.githubusercontent.com/AI4Bharat/NeMo/8dce88cf8e94963e2033c3137f7b9993b51db88a/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py). AI4Bharat's IndicVoices model uses the same multisoftmax idea with a hybrid objective and alpha 0.3 — [IndicVoices paper, §6](https://aclanthology.org/2024.findings-acl.639.pdf)

#### Inferences
- 10 ms frames × 4 subsampling = one encoder step per 40 ms, if the checkpoint follows the example config.
- `INDIC_DECODER='rnnt'` is commented "best accuracy" in the notebook; no measurement supporting that is in the repo.
- Transducer output still contains wrong words, but long invented passages over silence are chiefly an attention-decoder (Whisper) failure mode.

### 5.4 Whisper (pilot `large-v3`; live `medium`)

#### Takeaway
An encoder reads a fixed 30 s window; a decoder writes text one token at a time while attending to it, like a language model conditioned on sound. That gives fluent text and multilingual reach, and also the risk of fluent text that was never said.

#### Cited Findings
- **Encoder**: two width-3 convolutions with GELU (second has stride 2), sinusoidal positions, Transformer blocks. **Decoder**: learned positions, same width and depth — [Whisper paper, §2.2](https://arxiv.org/pdf/2212.04356)
- **Token sequence**: `<|startoftranscript|>` → language token (99 languages) or `<|nospeech|>` → `<|transcribe|>`/`<|translate|>` → optional `<|notimestamps|>` → text, with timestamps quantised to 20 ms — [§2.3](https://arxiv.org/pdf/2212.04356)
- Trained on 680,000 hours in 30 s segments — [§2.1](https://arxiv.org/pdf/2212.04356). Tamil's share: 136 hours of transcription (and 1,484 hours of Tamil→English translation) — [Appendix E figure](https://arxiv.org/pdf/2212.04356)
- Sizes: medium 769M parameters, large-v3 1,550M — [model card](https://huggingface.co/openai/whisper-large-v3)
- **Decoding safeguards**: beam of 5; retry at temperature +0.2 up to 1.0 when average log-probability < −1 or gzip compression ratio > 2.4 (a sign of loops); treat as silence when no-speech probability > 0.6 *and* log-probability < −1; condition on previous text — [§4.5](https://arxiv.org/pdf/2212.04356)
- **faster-whisper 1.1.1 defaults**: `beam_size=5`, `best_of=5`, temperatures 0–1.0, thresholds 2.4 / −1.0 / 0.6, `condition_on_previous_text=True`, `vad_filter=False`, `multilingual=False`, `hallucination_silence_threshold=None`, language detected from the first 30 s window with threshold 0.5 — [transcribe.py v1.1.1](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.1.1/faster_whisper/transcribe.py)
- **Known failures**: repeat loops, missing first/last words, and "complete hallucination" unrelated to the audio — [Whisper paper, §6](https://arxiv.org/pdf/2212.04356). About 1% of clips had entirely invented phrases in one English study, more often with long non-speech stretches — [Careless Whisper](https://arxiv.org/abs/2402.08021)

#### Inferences
- 3,000 mel frames ÷ stride 2 = 1,500 encoder positions per 30 s window. Short clips are padded, so a 2 s message costs about the same encoder work as a 30 s one.
- The live code installs whatever faster-whisper version is chosen later (nothing is pinned), so these defaults should be rechecked then.
- A single language token governs each clip, so mixed Tamil-English is decoded under one language. That is a structural weakness for this user's speech.

### 5.5 CTranslate2 and int8

#### Cited Findings
- faster-whisper is Whisper re-implemented on CTranslate2; it claims up to 4× the speed of openai/whisper at equal accuracy, with less memory — [faster-whisper README](https://github.com/SYSTRAN/faster-whisper)
- Upstream CPU benchmark, `small` model, i7-12700K, 8 threads: openai/whisper fp32 6m58s / 2,335 MB; faster-whisper fp32 2m37s / 2,257 MB; faster-whisper **int8 1m42s / 1,477 MB** — [README](https://github.com/SYSTRAN/faster-whisper)
- int8 stores each weight row as integers: scale = 127 ÷ max|row|, then round. Only embedding and linear layers are quantised; other layers stay floating-point — [CTranslate2 quantization](https://opennmt.net/CTranslate2/quantization.html)
- `medium` resolves to `Systran/faster-whisper-medium`, downloaded through the Hugging Face cache — [utils.py v1.1.1](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.1.1/faster_whisper/utils.py)

#### Inferences
- int8 on CPU trades a little precision for about a quarter of the weight size, which is why it suits a 16 GB laptop with no NVIDIA GPU. `medium` has about 3× the parameters of `small`, so expect it to be clearly slower than the figures above.

### 5.6 Silero VAD (offered by the library, not used by this code)

#### Cited Findings
- faster-whisper bundles Silero VAD; off by default for normal transcription — [README](https://github.com/SYSTRAN/faster-whisper)
- It scores 512-sample windows (32 ms at 16 kHz) with a small recurrent ONNX model; speech starts at probability ≥ 0.5 and ends below 0.35 for 2,000 ms, with 400 ms padding — [vad.py v1.1.1](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.1.1/faster_whisper/vad.py)
- **[A]** The pilot sets `vad_filter=False` (NB01 c6:L97); the live backend does not pass it (`asr.py:157`). IndicConformer has no VAD step.

#### Inferences
- Turning it on for the live path is a cheap way to reduce invented text on silent recordings. Untested here.

---

## 6. How accurate can this be on Tamil, mixed speech and phone audio?

### Takeaway
Published results show Tamil is hard for every model, error rates are far higher on natural Tamil than on mostly read test sets (for example Azure 61.2 against 31.5), and narrowband phone audio adds more. A Tamil-trained Conformer is far ahead of general Whisper on natural speech. No published figure exists for this exact checkpoint on this kind of audio, and the project has not measured its own.

### Cited Findings [B]
WER = word error rate; lower is better.

| Test | Speech type | Result for Tamil | Source |
|---|---|---|---|
| FLEURS | Read | Whisper small 35.2, medium 23.1, large 20.6, large-v2 17.5 | [Whisper paper, Table 13](https://arxiv.org/pdf/2212.04356) |
| Vistaar average | Mostly read | Google 33.6, Azure 31.5, IndicWav2Vec 34.4, IndicWhisper (fine-tuned medium) 25.3 | [Vistaar, Table 4](https://arxiv.org/pdf/2305.15386) |
| IndicVoices | Natural, includes 8 kHz calls | Whisper 78.4, Azure 61.2, USM 58.9, IndicASR 31.2 | [IndicVoices, Table 2](https://aclanthology.org/2024.findings-acl.639.pdf) |

- IndicASR is AI4Bharat's *multilingual* 130M hybrid CTC-RNNT Conformer: the same family, but **not** the checkpoint used here. It was trained on IndicVoices, so the test favours it; the Whisper size is not stated — [IndicVoices, §6](https://aclanthology.org/2024.findings-acl.639.pdf)
- **Why Tamil is hard**: Dravidian languages have longer words, larger vocabularies and less repetition; most Whisper errors are character substitutions inside words — [2026 study](https://arxiv.org/pdf/2606.09535)
- **Tamil-English mixing**: unmodified Whisper large-v3-turbo scored 58.31 WER on Tamil alone and 114.6 on Tamil-English (above 100 means more errors than reference words). Fine-tuning on single-language data made mixed speech worse (188.9); fine-tuning on synthetic mixed data brought it to 51.37. The mixed test set is synthetic: whole Tamil and English sentences joined, not real phrase-level mixing — [2025 study, Table 1](https://arxiv.org/pdf/2506.14177). The MUCS 2021 code-switching task covered only Hindi- and Bengali-English — [MUCS 2021](https://arxiv.org/pdf/2104.00235)
- **Phone audio**: on real 8 kHz Hindi customer calls, Whisper-large-v3 scored 49.2 overall and a NeMo Conformer 44.4; fine-tuning the NeMo model on call data brought it to 23.3 — [Responsible ASR, Table 2](https://arxiv.org/pdf/2606.18659). Hindi, not Tamil.
- Simulated 2G/GSM audio significantly degrades Hindi ASR, while the authors' 3G–5G conditions stay near clean. Competing background speech does the most damage, and neural bandwidth restoration can add artefacts, so classical resampling is safer — [2026 study](https://arxiv.org/pdf/2606.09335)
- **Diarization**: error rates for pyannote 3.1 range from 7.8% to 50.0% by dataset (DIHARD 3: 21.7%, VoxConverse: 11.3%). No telephone-only set is listed — [pipeline card](https://huggingface.co/pyannote/speaker-diarization-3.1)

### What the project itself knows [A]
- NB02 calls IndicConformer the "winning" pilot model (c0:L5), but no WER/CER report is in the repo; `docs/phase-5-angular-ui.md:101` says no command saves one.
- Pitch-based speaker guesses matched hand labels in 33 of 34 "Clear" pilot cases (`tools/audio_validator/README.md`), measured on mother's calls only.

### Inferences
- Transcripts likely contain frequent word errors, mostly near-miss spellings. That hurts keyword (sparse) search more than meaning-based (dense) search.
- Diarization mistakes put words in the wrong person's mouth, which is worse for a persona than a misspelling, and WER does not count them.
- Scoring raw strings with `jiwer` counts spelling, spacing, and script differences (English word in Tamil vs Latin letters) as errors, so it will overstate real mistakes on mixed speech.
- If references are accepted drafts, IndicConformer's WER would look artificially near zero. A fair test needs text typed by ear.

### Gaps
- No WER source for this exact checkpoint, and none for conversational Tamil-English phone calls.
- The original calls' sample rate and codec were not checked (`data/` is off limits). `memory/project-summary.md` calls the audio "16 kHz phone-quality", which describes the normalised files, not necessarily the source.

---

## 7. Where do the docs disagree with the code?

### Takeaway
The main paths are documented correctly; several setup details are out of date.

### Cited Findings [A]

| Doc says | Code does |
|---|---|
| `docs/phase-1-dataset-audio.md:170`: set `ASR_MODEL` to `whisper`, `indic` or `both` in NB02 | No such variable. NB02 is IndicConformer only (c0:L5, c9:L166) |
| Same line and `phase-1-step-by-step.md:166`: put full-batch WAVs on Google Drive for Colab or Kaggle | NB02 uses Kaggle paths; Drive is only an optional zip download (c2) |
| `phase-1-dataset-audio.md:186`: shards in `transcripts/shards/` | `transcripts_<persona>/shards/` (c3:L14, c9:L14) |
| `phase-1-step-by-step.md:76`: set `ENABLE_INDIC_ASR = True` in Cell 1 | No such variable; both models always run |
| NB01 (Kaggle) c0:L13: every WAV under `/kaggle/input` is processed | Reads `/kaggle/working/dataset` (c3:L7), so an attached dataset is not found unless copied there |
| `phase-1-dataset-audio.md` diagram: inventory checks clipping/noise | `inventory.py` does not; `audio_processor.py` checks clipping and level. Nothing measures noise |
| `docs/phase-4-voice.md` diagram: live ASR is faster-whisper | Not installed; `auto` ends at `local_fallback` |
| `.env.example`: lists only `VOICE_CHAT_RESPONDER` for voice | ASR settings exist in `config.py:69-72`; a user must find them there |
| `.env.example:28`: `DEFAULT_NUM_SPEAKERS=2` | Declared in `config.py:63` but read nowhere; the notebooks hard-code 2 |
| `dataset_validator.py` as a check for both personas | Clean voice minutes count only `speaker == "mother"` (`:152`), so sister's total is 0 |

### Gaps
- None of these were tested by running the notebooks.

---

## Source quality notes
- Upstream code links are pinned to the versions/commits used by the notebooks. The live path pins no version.
- Two 2026 arXiv papers (2606.09335, 2606.18659) test Hindi, and one (2606.09535) proposes its own method; none is about Tamil calls.
- Whisper's Tamil figures were read from the PDF text layer with rotated headers; column order was checked against neighbouring languages.
