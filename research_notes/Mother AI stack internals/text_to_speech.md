# Text-to-speech (TTS) voice synthesis

Checked 2027-01-01 by reading source; nothing was run. Each heading is tagged **[A: this code]** or **[B: technology]**. Paths in A are relative to the repo root. "Cell N" is the zero-based notebook cell, "line" the line inside that cell; the notebook's own comment numbers cells 1, 2, 3, 4, 4b, 5, 6, 7, so both are given where useful.

External code read for B: the public [AI4Bharat/IndicF5 repo](https://github.com/AI4Bharat/IndicF5) (main branch). The Hugging Face `model.py` that `AutoModel` actually runs is gated and was **not** readable, so settings from the public repo are "defaults of the public inference code", not proven run-time values.

---

## 1. [A: this code] Which engines exist, how one is chosen, and what happens when the GPU server is down

### Takeaway
There are only two client classes: a remote HTTP client (IndicF5 on Kaggle/Colab or on a local server) and a CPU tone generator. `auto` chooses between them **only by whether a URL is configured**, not by whether the server is alive. A dead server gives HTTP 503; there is no retry and no fallback to the tone generator.

### Cited Findings
| `VOICE_TTS_BACKEND` / request `backend` | Class used | Model name sent | If no URL is set |
| :--- | :--- | :--- | :--- |
| `auto` (default) | remote if `VOICE_TTS_COLAB_URL` is non-empty, else tones | `VOICE_TTS_MODEL` (`indicf5`) | tone generator |
| `local_fallback` | `LocalFallbackTTSBackend` | none | works, tones only |
| `colab_http` | `ColabHTTPTTSBackend` | `VOICE_TTS_MODEL` | error, 503 |
| `indicf5` | `ColabHTTPTTSBackend` | `indicf5` | error, 503 |
| `indic_speak` | `ColabHTTPTTSBackend` | `indic_speak` | error, 503 |

- The table is `create_tts_backend` — [tts.py:331-375](../../backend/app/voice/tts.py#L331). Allowed names — [tts.py:33-35](../../backend/app/voice/tts.py#L33). Unknown name: `AudioValidationError`, HTTP 400.
- Defaults: backend `auto`, model `indicf5`, URL `None`, sample rate 16000, timeout 60 s, upload limit 26,214,400 bytes (25 MB), no default reference — [config.py:67-80](../../backend/app/core/config.py#L67).
- A request can override the backend per call (`backend` on `/voice/synthesize`, `tts_backend` on `/chat/voice`) — [voice.py:259-263](../../backend/app/api/v1/voice.py#L259), [voice.py:402-406](../../backend/app/api/v1/voice.py#L402).
- **Server down:** any `httpx.HTTPError` (refused, DNS, timeout) becomes `VoiceBackendUnavailableError`; any non-200 status does too, with the first 300 characters of the remote body in the message — [tts.py:267-282](../../backend/app/voice/tts.py#L267). The API maps it to **503** — [voice.py:86-97](../../backend/app/api/v1/voice.py#L86). One `httpx.post`, no retry loop.
- Error mapping: too large 413, bad audio format 415, backend unavailable 503, other voice validation 400, schema validation 422 — [voice.py:86-97](../../backend/app/api/v1/voice.py#L86).
- **`local_fallback` is not speech.** It adds four harmonics of a sine wave with a syllable-like envelope, 5.2 Hz vibrato and a pitch taken from the reference clip (default 195 Hz). Length is `0.45 + 0.055 × characters`, limited to 0.6-15 s. The words are not spoken — [audio_utils.py:402-506](../../backend/app/voice/audio_utils.py#L402). The UI labels it "This audio is a test tone, because no voice model is connected." — [chat.html:114-118](../../frontend/src/app/chat/chat.html#L114).
- IndicF5 is the only real model the servers accept. Both exclude XTTS-v2 ("does not support Tamil") and Indic-Speak ("preset speakers only, no voice cloning") — notebook 03 cell 1 lines 26-30; [server.py:30-34](../../tools/indicf5_local/server.py#L30).

### Inferences
- `indic_speak` is a dead option: the backend accepts it, the server answers 400 "Unknown model", and the user sees 503.
- In `/chat/voice` the TTS call comes last, so a dead server loses the whole reply after speech recognition and the LLM have already run; the response has no text-only form ([voice.py:409-448](../../backend/app/api/v1/voice.py#L409)). Typed chat is unaffected because audio is requested separately.
- The 503 `detail` contains the remote URL when the connection fails, and the UI shows `detail` as is ([chat-api.ts:138-143](../../frontend/src/app/core/chat-api.ts#L138)). So the private tunnel address can appear on screen and in screenshots.
- With `VOICE_TTS_COLAB_URL=http://127.0.0.1:8020/...` and the backend in Docker, `127.0.0.1` means the backend container, not the PC. The local server README assumes a backend started by hand.

### Gaps
- `.env` was not opened (privacy), so real values are not verified. `memory/handoff.md` says the configured address is currently dead.

---

## 2. [A: this code] One synthesis request, step by step

### Takeaway
"Listen" in the chat sends the reply text to `/voice/synthesize`; the backend picks the persona's first reference clip and its transcript, sends both with the text to the GPU server, saves the returned WAV with a JSON label file, and the browser then fetches that WAV by ID.

### Cited Findings
**1. Browser.** `togglePlay` runs only on a click; replies are not spoken automatically. It removes citations (`spokenText`), refuses more than 2,000 characters, then POSTs JSON `{persona_id, text, language}` — [chat.ts:195-235](../../frontend/src/app/chat/chat.ts#L195), [chat-api.ts:106-113](../../frontend/src/app/core/chat-api.ts#L106), [citations.ts:75-81](../../frontend/src/app/core/citations.ts#L75).

**2. Request checks.** Text is 1-2,000 characters after trimming; `reference_text` up to 1,000; `language` is `auto`, `ta`, `en` or `ta-en`; `response_format` is `json` or `wav` — [schemas/voice.py:15-46](../../backend/app/schemas/voice.py#L15). JSON, multipart and URL-encoded bodies are accepted; only multipart can carry a clip — [voice.py:174-237](../../backend/app/api/v1/voice.py#L174).

**3. Persona scope.** `settings_for_persona` replaces the reference clip and output folder with the persona's own — [personas.py:135-155](../../backend/app/core/personas.py#L135).

**4. Reference clip.** Order: uploaded clip → `reference_audio_path` → persona default — [voice.py:151-171](../../backend/app/api/v1/voice.py#L151).
- Persona default = alphabetically first `<speaker>_ref_*.wav` in `data/curated/<persona>/voice_upload/` — [personas.py:84-88](../../backend/app/core/personas.py#L84).
- `VOICE_DEFAULT_REFERENCE_AUDIO` replaces it for `mother` only — [personas.py:151-154](../../backend/app/core/personas.py#L151).
- **Voice mix-up guard:** any persona other than `mother` without a clip is refused with 400 on a cloning backend, because the server might answer in another person's voice — [voice.py:72-83](../../backend/app/api/v1/voice.py#L72).

**5. Reference text.** Explicit `reference_text` wins; otherwise the `.txt` with the same name as the clip. For an uploaded clip the `.txt` lookup is deliberately off — [tts.py:117-133](../../backend/app/voice/tts.py#L117), [tts.py:260-265](../../backend/app/voice/tts.py#L260).

**6. Text preparation.** Only `.strip()` and language detection. `auto` looks at scripts: Tamil + Latin letters = `ta-en`, Tamil = `ta`, Latin = `en`; `unknown` becomes `en` — [tts.py:57-69](../../backend/app/voice/tts.py#L57), [text_processor.py:39-49](../../backend/app/ingestion/text_processor.py#L39). There is **no** number expansion, abbreviation handling, transliteration, emoji removal or sentence splitting in the project; splitting happens inside IndicF5 (section 5).

**7. Reference audio preparation.** The clip is converted to mono 16-bit WAV at `VOICE_TTS_DEFAULT_SAMPLE_RATE` (16 kHz) **before upload** — [tts.py:72-114](../../backend/app/voice/tts.py#L72). A 16-bit mono WAV already at that rate passes unchanged; other 16-bit WAVs use a pure-Python linear-interpolation resampler; everything else goes through FFmpeg — [audio_utils.py:269-302](../../backend/app/voice/audio_utils.py#L269), [audio_utils.py:345-399](../../backend/app/voice/audio_utils.py#L345).

**8. HTTP contract with the remote server** — [tts.py:245-306](../../backend/app/voice/tts.py#L245)

| Part | Value |
| :--- | :--- |
| Method and URL | `POST` to `VOICE_TTS_COLAB_URL` exactly as configured (must include `/synthesize`) |
| Form fields | `text`, `language`, `model`, and `reference_text` if known |
| File | `reference_audio`, `audio/wav` |
| Authentication | **None**: no header or token is sent, and neither server checks one |
| Timeout | `VOICE_TTS_TIMEOUT_SECONDS`, default 60 s |
| Accepted answers | `audio/wav` bytes, or JSON with `audio_base64` (and optional `model_name`) |

- The backend validates the answer as non-empty 16-bit PCM WAV; an invalid one is a 503 — [tts.py:308-313](../../backend/app/voice/tts.py#L308). It does not call `/health` first.
- The call is blocking and runs in a thread pool, so the API stays responsive — [voice.py:265](../../backend/app/api/v1/voice.py#L265).

**9. Save.** Writes `voice_<12 hex>.wav` and `.json` in `data/intermediate/voice_outputs/<persona>/`. The JSON holds the text, model, duration and AI-generated fields. Any path under `data/raw` is rejected — [tts.py:378-425](../../backend/app/voice/tts.py#L378), [audio_utils.py:54-82](../../backend/app/voice/audio_utils.py#L54), [personas.yaml:17](../../backend/app/core/personas.yaml#L17).

**10. AI-generated marking.** JSON response: `ai_generated: true`, `ai_generated_label: "AI-generated"`, `memory_type: "generated"`. Raw WAV: headers `X-Mother-AI-Generated`, `-Label`, `-Memory-Type`, `-Persona` — [voice.py:54-62](../../backend/app/api/v1/voice.py#L54), [voice.py:297-313](../../backend/app/api/v1/voice.py#L297). No label is written into the WAV itself, and there is no spoken notice or watermark. The UI shows no label per reply, by a recorded user decision (`memory/decisions.md`, 2026-12-31).

**11. Playback.** The response contains both `audio_base64` and a URL. The UI uses the URL: it adds `persona_id`, sets `audio.src`, and the browser GETs `/voice/audio/{id}`. The URL is kept on the message, so a second click does not synthesize again — [chat.ts:204-220](../../frontend/src/app/chat/chat.ts#L204), [chat-api.ts:129-135](../../frontend/src/app/core/chat-api.ts#L129). The GET route checks the ID pattern and folder — [voice.py:316-342](../../backend/app/api/v1/voice.py#L316).

**Voice chat** (`POST /chat/voice`) uses the same steps 3-10 after speech recognition and the responder; citations are removed from the spoken text — [voice.py:345-471](../../backend/app/api/v1/voice.py#L345), [chat_service.py:354-390](../../backend/app/intelligence/chat_service.py#L354).

- [B] In httpx a timeout is per operation ("maximum duration to wait for a chunk of data to be received"), not a limit on the whole request — [httpx docs](https://www.python-httpx.org/advanced/timeouts/). Nginx waits up to 300 s — [nginx.conf:16](../../frontend/nginx.conf#L16).

### Inferences
- The server sends nothing until generation finishes, so the 60 s read timeout is in practice the maximum generation time. The project docs suggest 120 s for GPU and 180 s for the CPU server.
- Clip `_01` is used because its **length** is closest to 8 s (section 4), not because it sounds best. Choosing `REFERENCE_CLIP` in the notebook does not change it: the backend always sends its own clip. For `mother`, set `VOICE_DEFAULT_REFERENCE_AUDIO`; for `sister` there is no such setting, so her files must be renamed or exported again.
- Converting to 16 kHz limits even a better, wide-band clip to content below 8 kHz. The linear resampler has no anti-aliasing filter, so a 44.1/48 kHz WAV could also gain aliasing noise. This matters if a clean voice note replaces phone clips; setting `VOICE_TTS_DEFAULT_SAMPLE_RATE=24000` should avoid it (untested).
- The CLI (`python -m app.voice.tts`) is not persona-aware: it uses only `--ref` or `VOICE_DEFAULT_REFERENCE_AUDIO` and saves to the unscoped output folder ([tts.py:476-510](../../backend/app/voice/tts.py#L476)).

### Gaps
- No automatic deletion of old generated audio was seen in the files read; disk growth was not measured.

---

## 3. [A: this code] The remote server: notebook 03, and how the local server differs

### Takeaway
Notebook 03 is both an evaluation tool and an optional GPU server. It runs IndicF5 in a separate Python 3.10 process and exposes FastAPI through ngrok or cloudflared, with no authentication. `tools/indicf5_local/server.py` offers the same contract on `127.0.0.1` only and can use the CPU.

### Cited Findings
**Notebook flow** ([03_tts_voice_evaluation.ipynb](../../notebooks/03_tts_voice_evaluation.ipynb))

| Cell (own number) | What it does |
| :--- | :--- |
| 1 (1) | Settings: `PERSONA_ID`, `LOAD_GPU_TTS_WEIGHTS=False`, `ENABLE_GPU_HTTP_SERVER=False`, `TUNNEL_PROVIDER='ngrok'`, port 8080. Detects Colab/Kaggle, can download clips from Google Drive with `gdown`, finds `*<persona>*ref*.wav` and `.txt` |
| 2 (2) | Measures clean minutes in `voice_dataset.jsonl` |
| 3 (3) | 36 fixed sentences: 12 Tamil, 12 English, 12 mixed |
| 4 (4) | Builds the IndicF5 environment and starts the worker |
| 5 (4b) | Plays each original clip, then three test sentences in the cloned voice |
| 6 (5) | Runs the 36-sentence benchmark |
| 7 | Zips `/kaggle/working` |
| 8 (6) | Saves `tts_evaluation_report.json` and prints a table |
| 9 (7) | Starts the HTTP server and tunnel |

- **Isolated environment:** `uv` creates `/tmp/indicf5env` with Python 3.10, `torch==2.5.1`, `torchaudio==2.5.1`, `transformers==4.49.0`, `numpy==1.26.4` and `f5_tts` from the AI4Bharat repo — cell 4 lines 96-110.
- **Model loading:** `AutoModel.from_pretrained('ai4bharat/IndicF5', trust_remote_code=True, token=HF_TOKEN).to('cuda')`; it exits if CUDA is missing — cell 4 lines 70-76.
- **Worker protocol:** one JSON line in, one out; audio passes through `ref.wav` and `out.wav`. Output is 24 kHz PCM16 — cell 4 lines 77-92, 145-156.
- **Silence retry:** up to 3 attempts; peak ≤ 0.001 or non-finite counts as silent — cell 4 lines 80-89.
- **Never tones in GPU mode:** if loading fails, the notebook stops. In a dry run (`LOAD_GPU_TTS_WEIGHTS=False`) the engine makes tones — cell 4 lines 159-185.
- **Endpoints:** `GET /health` returns status, candidates and exclusions. `POST /synthesize` takes the fields in section 2. Unknown model, missing transcript, or a missing clip for a non-`mother` persona returns 400 — cell 9 lines 13-47.
- **Tunnel:** uvicorn listens on `127.0.0.1:8080` in the notebook. ngrok needs the `NGROK_AUTHTOKEN` secret and can use a fixed `NGROK_DOMAIN`; cloudflared needs no account and prints a new address each run — cell 9 lines 49-81.

**Differences**

| | Notebook 03 | `tools/indicf5_local/server.py` |
| :--- | :--- | :--- |
| Hardware | CUDA required | `auto`, `cpu`, `cuda` ([91-107](../../tools/indicf5_local/server.py#L91)) |
| Network | Public tunnel | Refuses non-loopback hosts ([73-88](../../tools/indicf5_local/server.py#L73)), port 8020 |
| Model process | Separate worker | Same process, lazy load or `--preload`, thread lock ([160-252](../../tools/indicf5_local/server.py#L160)) |
| No clip sent | Uses its own clip for `mother`, 400 for others | Uses `--default-ref-audio` if given, else 400 |
| Upload limit | None in the server | 25 MB, 413 |
| Silent after 3 tries | Uncaught `NoAudioError` (HTTP 500) | 502 |
| Load failure | Notebook stops | 503 |
| Health detail | Minimal | Also device, loaded, sample rate |
| Purpose | Evaluation and serving | Serving only |

- The local README expects about 15-30+ s per short sentence on the i7-8650U laptop and recommends a 180 s timeout — [README.md](../../tools/indicf5_local/README.md).

### Inferences
- Both servers call blocking model code inside `async def`, so they handle one request at a time and `/health` does not answer during generation.
- **Privacy and security:** while the tunnel runs, anyone who knows the URL can use it. The reference clip, its transcript and the reply text leave the computer on every request, and pass through the tunnel provider and Kaggle/Colab. A shared secret header would be a small, useful addition.
- `trust_remote_code=True` runs Python from the model repository. No revision is pinned, nor is a commit for the `f5_tts` install, so behaviour can change between sessions.

### Gaps
- No tunnel or GPU run was observed. The 15-30+ s figure is labelled an expectation in the README; no measurement behind it was found. GPU speed for this project is not recorded in the files read.

---

## 4. [A: this code] How clips are exported and how quality is scored

### Takeaway
The exporter cuts verified, non-overlapping 2.5-12 s turns and picks up to 10 reference clips nearest 8 s. The evaluator checks only that audio is usable and how long it took; likeness to the person is a human 1-5 rating. There is no automatic speaker-similarity score.

### Cited Findings
**Exporter** ([dataset_exporter.py](../../backend/app/voice/dataset_exporter.py))
- Keeps a turn if the speaker matches, `verified` is `true`, `text_original` is filled, there is no overlap, and it lasts 2.5-12 s — lines 37-51, 79-80.
- Cuts WAV frames without resampling or noise reduction — lines 54-64. Source audio was normalised earlier to 16 kHz mono ([config.py:64](../../backend/app/core/config.py#L64)).
- Rejects clips with RMS below -35 dBFS or more than 0.5% clipped samples — lines 142-146, [audio_processor.py:109-116](../../backend/app/ingestion/audio_processor.py#L109). Background noise is not measured.
- References: clips ≥ 5 s, sorted by distance from 8.0 s, first 10, saved as `<speaker>_ref_NN.wav` + `.txt` — lines 166-174.
- `voice_upload/voice_dataset.jsonl` leaves out `source_file`, because call filenames contain phone numbers — lines 176-180.
- Stops on duplicate segment IDs, and on existing files without `--overwrite` — lines 100-104, 116-121.

**Evaluator** ([voice_evaluator.py](../../backend/app/voice/voice_evaluator.py))
- Same 36 sentences: 12 per language group, each with 4 everyday, 4 question, 4 long.
- Automatic values: duration, latency, real-time factor (`latency / duration`), RMS, clipping ratio — lines 476-489.
- **Pass** = duration > 0, RMS > -60 dBFS, clipping < 5%, and marked AI-generated — lines 491-496.
- Human ratings, 1.0-5.0: pronunciation accuracy, voice similarity, naturalness, rhythm, code switching, audio artifacts — lines 27-34, [schemas/voice.py:104-114](../../backend/app/schemas/voice.py#L104). They come from a `--ratings` JSON file; without one the status is `pending_human_or_colab_review` — lines 394-437.
- The Evaluation screen says so: "Checks the file, not the likeness" and "Nobody has rated how much it sounds like the real voice yet." — [score-tables.ts:131-155](../../frontend/src/app/evaluation/score-tables.ts#L131).
- `estimated_pitch_hz` is a rough zero-crossing estimate, clamped to 85-320 Hz ([audio_utils.py:153-183](../../backend/app/voice/audio_utils.py#L153)). It only sets the pitch of test tones and is not a similarity score.

### Inferences
- Test tones pass the automatic check, so a 36/36 pass rate says nothing about speech. Check the `backend` field in the report.
- The backend evaluator does not catch per-sentence errors, so one failed remote sentence ends the run (lines 477-482, 691-699). The notebook records a silent sentence and continues (cell 6 lines 44-61).
- Dataset measurement in the backend evaluator counts only `speaker == "mother"` (line 361), so it reports 0 clean minutes for `sister`. The notebook version uses `PERSONA_ID`.
- An objective option exists: the upstream code includes an ECAPA-TDNN speaker model for evaluation ([f5_tts/eval](https://github.com/AI4Bharat/IndicF5/tree/main/f5_tts/eval)). This project does not use it.

### Gaps
- Clip counts were not checked (files under `data/` were not opened). `memory/handoff.md` reports mother 382 clips (40 min) with 10 references, and sister 6,554 clips (443 min) with 7 references. It also warns that "verified" may not mean checked by ear, so clip transcripts may be wrong.
- No completed human likeness rating was found.

---

## 5. [B: technology] How IndicF5 / F5-TTS works internally

### Takeaway
IndicF5 uses the F5-TTS design. It treats cloning as filling in a gap: given the reference sound plus the text of the reference **and** the new sentence, it generates the missing part of a mel spectrogram. It starts from noise and follows a learned flow in 32 steps; a vocoder (Vocos) then turns the spectrogram into 24 kHz sound.

```mermaid
flowchart LR
    RA["Reference WAV"] --> RM["Mel spectrogram<br/>100 bands, 93.75 frames/s"]
    RT["Reference text + new text"] --> TE["Characters + filler tokens<br/>ConvNeXt V2 text encoder"]
    N["Random noise<br/>length = reference + estimate"] --> D
    RM --> D["Diffusion Transformer<br/>32 steps x 2 passes (CFG)"]
    TE --> D
    D --> CUT["Drop the reference part"]
    CUT --> V["Vocos vocoder"] --> W["24 kHz audio"]
```

### Cited Findings
**Flow matching with an optimal-transport (OT) path**
- Flow matching trains a network to predict a velocity field that carries noise to data. It is a "simulation-free approach": training solves no differential equation — [Lipman et al.](https://arxiv.org/abs/2210.02747).
- The ideal objective cannot be computed directly, but the *conditional* version, built from one data sample at a time, has identical gradients (Theorem 2) — [paper, sec. 3.2](https://arxiv.org/pdf/2210.02747).
- OT path: mean and standard deviation change linearly with time, giving `ψ_t(x) = (1 − (1 − σ_min)t)x + t·x1`. Samples move "in straight line trajectories and with constant speed" (eqs. 20-23) — [paper](https://arxiv.org/pdf/2210.02747). The straight lines are the *conditional* paths.
- In code: `φ = (1 − t)·x0 + t·x1`, target `flow = x1 − x0`, mean squared error on the masked part only — [cfm.py:249-285](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/cfm.py#L249).

**Text-guided infilling**
- In training, 70-100% of mel frames are masked and the model rebuilds them from the visible audio and the full text — [F5-TTS paper](https://arxiv.org/html/2410.06885).
- At inference the reference is the visible part. The text is `reference text + new text`; after sampling, reference frames are cut off — [utils_infer.py:440-471](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L440).
- This is why the transcript must be exact: it tells the model which sounds match which characters.

**Text input: filler tokens and ConvNeXt V2**
- The text is a sequence of characters, extended with a filler token to the same length as the mel sequence — [paper](https://arxiv.org/html/2410.06885). In code the filler is index 0; text is padded, embedded, given positions and passed through ConvNeXt V2 blocks — [dit.py:32-69](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/backbones/dit.py#L32).
- There is no phoneme converter, forced aligner or duration predictor. Attention learns the alignment. Removing the text encoder made F5-TTS fail to learn alignment in the ablation — [paper](https://arxiv.org/html/2410.06885).
- A character missing from the vocabulary silently becomes index 0, the same index as a space — [utils.py:88-118](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/utils.py#L88).

**Diffusion Transformer (DiT)**
- 22 layers, 16 heads, width 1024, feed-forward 2048; text branch 4 ConvNeXt V2 layers, width 512; 335.8M parameters. It uses rotary positions, and the time step controls each block through adaLN-zero — [paper](https://arxiv.org/html/2410.06885). The base config in the IndicF5 repo has the same sizes — [F5TTS_Base_train.yaml](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/configs/F5TTS_Base_train.yaml).
- Per frame, the input is noisy mel + reference mel + text features, joined and projected — [dit.py:75-87](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/backbones/dit.py#L75).
- The published IndicF5 checkpoint holds 350,681,834 float32 values, 1.40 GB — [HF API](https://huggingface.co/api/models/ai4bharat/IndicF5).

**How speech length is estimated**
```
total_frames = ref_frames + ref_frames / ref_text_bytes × new_text_bytes / speed
```
- Counted in **UTF-8 bytes** — [utils_infer.py:445-452](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L445). The paper describes the ratio in characters — [paper](https://arxiv.org/html/2410.06885).
- The length is fixed before generation, so the model must fit the words into it.

**Classifier-free guidance (CFG)**
- Each step runs the model twice, with and without conditions: `pred + (pred − null_pred) × cfg_strength` — [cfm.py:162-176](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/cfm.py#L162). Strength 2 is the default. Training supports it by dropping audio with rate 0.3 and all conditions with rate 0.2 — [paper](https://arxiv.org/html/2410.06885).

**Sway sampling, solver and steps (NFE)**
- `t' = t + s·(cos(πt/2) − 1 + t)` with `s = −1` puts more steps near the start, where the overall shape forms — [paper](https://arxiv.org/html/2410.06885), [cfm.py:196-200](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/cfm.py#L196). By calculation, half of the steps are used by t' ≈ 0.29.
- Public inference defaults: Euler solver, 32 steps, CFG 2.0, sway −1.0, speed 1.0 — [utils_infer.py:40-53](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L40).
- For F5-TTS on an RTX 3090, 10 s of speech: real-time factor 0.31 at 32 steps and 0.15 at 16, with word error rate 2.42 and 2.53 — [paper](https://arxiv.org/html/2410.06885).

**Mel settings and Vocos**
- 24 kHz, 100 mel bands, FFT 1024, window 1024, hop 256 — [modules.py:75-101](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/modules.py#L75). So 24000 / 256 = 93.75 frames per second.
- The mel has no phase. Vocos predicts magnitude and phase for each frame, then uses an inverse short-time Fourier transform, instead of the learned upsampling used by HiFi-GAN-type vocoders — [Vocos paper](https://arxiv.org/pdf/2306.00814).
- It keeps one time resolution throughout, uses ConvNeXt blocks and is trained as a GAN on LibriTTS. Size 13.5M; speed 6,697× real time on an A100 and 170× on a server CPU (EPYC 7542, batch of 16 one-second clips) — [Vocos paper, sec. 3.2, 4.3, table 6](https://arxiv.org/pdf/2306.00814).
- The public code loads `charactr/vocos-mel-24khz` — [utils_infer.py:92-115](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L92); its config matches the mel settings — [config](https://huggingface.co/charactr/vocos-mel-24khz/blob/main/config.yaml).

**Reference and long-text handling in the public code**
- Reference clips over 15 s are shortened, preferably at a silence; edge silence is trimmed; 50 ms of silence is added; the text must end with ". " — [utils_infer.py:281-350](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L281).
- The clip is raised to RMS 0.1 if quieter and resampled to 24 kHz; output is scaled back to the original loudness — [utils_infer.py:422-475](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L422).
- Long text is split only at `; : , . ! ?` followed by a space (or full-width marks). Byte budget: `ref_bytes / ref_seconds × (25 − ref_seconds)`. Parts are generated one by one with the same reference and joined with a 0.15 s cross-fade — [utils_infer.py:61-88](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L61), [374-376](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L374), [483-518](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/utils_infer.py#L483).
- One generation is limited to 4,096 frames including the reference — [cfm.py:93, 136-138](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/model/cfm.py#L136). That is about 43.7 s. The README advises 30 s — [infer README](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/README.md).

**IndicF5 data, languages, licence, access**
- 1,417 hours from Rasa, IndicTTS, LIMMITS and IndicVoices-R. 11 languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, **Tamil**, Telugu. English is not listed — [IndicF5 README](https://github.com/AI4Bharat/IndicF5).
- Model card licence: MIT. Access is gated with automatic approval: log in and accept the terms. Users may clone only voices they have explicit permission to use — [model card](https://huggingface.co/ai4bharat/IndicF5), [HF API](https://huggingface.co/api/models/ai4bharat/IndicF5).
- The original F5-TTS code is MIT, but its pretrained models are CC-BY-NC — [F5-TTS README](https://github.com/SWivid/F5-TTS#license).
- The IndicF5 card now recommends Indic-Speak as newer and better — [model card](https://huggingface.co/ai4bharat/IndicF5).

**Why the other models are excluded**
- XTTS-v2 lists 17 languages; Hindi is the only Indian one and Tamil is absent. Licence: Coqui Public Model License — [XTTS-v2 card](https://huggingface.co/coqui/XTTS-v2).
- Indic-Speak's card says "No voice cloning. Voices come from the library only." — [Indic-Speak card](https://huggingface.co/bodhan-ai/indic-speak). Better general speech does not help here, because the goal is one specific voice.

### Inferences
- **Why CPU is slow:** 32 steps × 2 CFG passes = 64 runs of a ~336M-parameter transformer for each text part. Every run also covers the reference frames: an 8 s clip and 5 s of new speech give about 1,219 frames. Self-attention cost grows with the square of length. Vocos adds little.
- A shorter reference and fewer steps would both cut time. This project exposes no setting for steps, CFG, speed or seed.
- Text budget example: with an 8 s reference, each part may hold about 17 s of speech at the reference's pace.
- Results differ from run to run because generation starts from random noise and the project sets no seed; this is also why its silence retry can work.
- The checkpoint's 350.7M values are close to 335.8M (F5-TTS) + 13.5M (Vocos), which suggests that it includes the vocoder. Not confirmed.

### Gaps
- The gated `model.py` was not read. That it calls this preprocessing with these defaults is likely but unconfirmed.
- The IndicF5 card and README give no benchmark results, and do not say whether the model was trained from scratch or from F5-TTS weights. The latter could matter for the licence.

---

## 6. Known limits

### Takeaway
The main risks are phone-quality references, mixed Tamil-English timing, and text that nobody normalises (digits, abbreviations, long unpunctuated sentences). None has been measured in this project.

### Cited Findings
**[A: this code]**
- References are 16 kHz clips cut from calls, sent at 16 kHz, while output is 24 kHz (sections 2-4). The project doc also expects a phone-call sound — [phase-4-voice-synthesis.md](../../docs/phase-4-voice-synthesis.md).
- No number or abbreviation handling — [tts.py:57-69](../../backend/app/voice/tts.py#L57). The benchmark has no digits; it even spells "ten o'clock" (cell 3, `ta_en_04`), so this weakness would not show.
- `language` is sent but has no effect on IndicF5: the local server deletes it ([server.py:226](../../tools/indicf5_local/server.py#L226)) and the notebook worker never receives it.

**[B: technology]**
- F5-TTS guidance: keep the reference under the limit and leave silence at its end to avoid cut words; uppercase letters are read one by one; punctuation creates pauses; convert numbers yourself — [IndicF5 infer README](https://github.com/AI4Bharat/IndicF5/blob/main/f5_tts/infer/README.md).
- F5-TTS authors note a lack of fine control over emotion and similar details — [paper](https://arxiv.org/html/2410.06885).

### Inferences
- **Phone quality:** 16 kHz audio has nothing above 8 kHz, and resampling to 24 kHz cannot restore it. Real call audio is probably narrower. The model also copies the reference's sound, so a muffled clip tends to give a muffled voice.
- **Mixed text:** Tamil letters take 3 bytes and English letters 1. "நல்லா இருக்கியா?" is 44 bytes; "Are you well?" is 13. With a Tamil reference, English words therefore get far too little time and may sound rushed. Writing them in Tamil script is the workaround in the project doc. With an English-heavy reference the effect reverses and Tamil may drag. English is also outside the listed languages.
- **Long sentences:** a long sentence without punctuation is not split and may exceed the trained length or the 43.7 s cap. The API's 2,000-character limit is far above one part, so long replies need several parts and may pass the 60 s timeout.
- **Digits:** dates, times and amounts in Tamil replies are unpredictable. Expanding them to words before synthesis is the simplest improvement.
- **Wrong transcripts:** an incorrect `.txt` harms both alignment and the length estimate.

### Gaps
- No measurements exist for these effects on the project's voices. Whether the IndicF5 vocabulary includes Latin letters and digits is unknown (gated file).

---

## 7. [A: this code] Mismatches between repo docs and code

### Takeaway
The code is consistent about IndicF5 only; several docs still present Indic-Speak as a candidate, and the settings template lacks the TTS settings.

### Cited Findings
| Doc says | Code does |
| :--- | :--- |
| [README.md:318](../../README.md#L318), [notebooks/README.md](../../notebooks/README.md) and the diagram in [phase-4-voice.md](../../docs/phase-4-voice.md): Indic-Speak is evaluated or used | Notebook and local server exclude it; the backend still accepts `indic_speak`, which can only fail |
| `memory/project-summary.md` calls `.env.example` the settings template | `.env.example` has no `VOICE_TTS_*` or `VOICE_DEFAULT_REFERENCE_AUDIO`; its only `VOICE_` line is `VOICE_CHAT_RESPONDER` (line 54) |
| [phase-4-voice-synthesis.md](../../docs/phase-4-voice-synthesis.md) "Where things stand (2026-12-25)": 11 clips, about 2 minutes verified | `memory/handoff.md` reports 382 and 6,554 clips |
| [phase-4-step-by-step.md](../../docs/phase-4-step-by-step.md) describes Phases 2-3 as on hold | They are built; `VOICE_CHAT_RESPONDER=phase3` uses them ([deps.py:181-195](../../backend/app/api/deps.py#L181)) |
| Step-by-step guide sets the timeout to 120 s, local README to 180 s | The default is 60 s ([config.py:77](../../backend/app/core/config.py#L77)) |

### Inferences
- With only the default 60 s, the CPU server is likely to time out on anything longer than a short sentence.

### Gaps
- Consent: `memory/handoff.md` (plan step 5) still lists "Confirm permission to clone each voice" as open. The final document should not state that consent is confirmed.
