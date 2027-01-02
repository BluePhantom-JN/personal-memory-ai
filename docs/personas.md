# Personas (Mom and Sister)

One backend and one UI serve several people's memories. Each person is a **persona** with an ID: `mother` (the default) and `sister`. MongoDB, Qdrant, the embedding model, and the LLM connection are shared; everything personal is separate.

```mermaid
flowchart LR
    UI["Angular switcher<br/>(Amma / Sister)"] -->|persona_id| API["FastAPI"]
    API --> REG["personas.yaml"]
    REG --> M["mother<br/>mother_ai + mother_ai_memories"]
    REG --> S["sister<br/>sister_ai + sister_ai_memories"]
    SHARED["Shared: embedding model, LLM client"] --- API
```

## What belongs to a persona

Defined in [personas.yaml](../backend/app/core/personas.yaml), loaded by [personas.py](../backend/app/core/personas.py):

| | `mother` | `sister` |
| :--- | :--- | :--- |
| Name in the UI | Amma | Sister |
| Speaker labels (them / you) | `mother` / `son` | `sister` / `brother` |
| MongoDB database | `mother_ai` | `sister_ai` |
| Qdrant collection | `mother_ai_memories` | `sister_ai_memories` |
| Personality | [mother.yaml](../backend/app/intelligence/personas/mother.yaml) | [sister.yaml](../backend/app/intelligence/personas/sister.yaml) |
| Curated data | `data/curated/mother/` | `data/curated/sister/` |
| Reference voice clips | `data/curated/mother/voice_upload/mother_ref_*.wav` | `data/curated/sister/voice_upload/sister_ref_*.wav` |
| Generated audio | `data/intermediate/voice_outputs/mother/` | `data/intermediate/voice_outputs/sister/` |

The app does not start if two personas share a database, collection, or data folder.

| Setting (`.env`) | Default | Meaning |
| :--- | :--- | :--- |
| `PERSONAS_CONFIG_PATH` | `./backend/app/core/personas.yaml` | Registry file |
| `DEFAULT_PERSONA_ID` | `mother` | Persona of requests without a `persona_id` |
| `VOICE_REFERENCE_CLIPS` | `{}` | Reference clip of each persona, as one line of JSON |

### Choose the reference clip

```ini
VOICE_REFERENCE_CLIPS={"mother":"mother_ref_01","sister":"sister_ref_02"}
```
- Use the clip's name in that persona's `voice_upload/` folder. Its `.txt` file must hold the exact words spoken.
- Order: this setting, then `VOICE_DEFAULT_REFERENCE_AUDIO` (`mother` only), then the persona's first clip by name.
- Another persona's clip, a path, or an unknown persona is an error. If the file is missing, voice requests get `400`; no other clip is used instead.
- Apply a change with `docker compose -f docker/docker-compose.yml up -d backend`, or restart uvicorn. The Kaggle notebook needs no change, because the backend sends the clip with each request.

The older settings `MONGODB_DB_NAME`, `QDRANT_COLLECTION`, `CURATED_DIR`, `VOICE_OUTPUT_DIR`, `PERSONALITY_CONFIG_PATH`, and `VOICE_DEFAULT_REFERENCE_AUDIO` now apply to `mother` only, and only when changed from their defaults.

## API

`GET /api/v1/personas` lists the personas: names, example questions, and `has_reference_voice`. It returns no paths or database names.

Every other data endpoint takes an optional `persona_id`:

| Endpoint | Where |
| :--- | :--- |
| `POST /chat`, `POST /voice/synthesize` | JSON body (or form field for synthesize) |
| `POST /chat/voice` | Form field |
| `GET /chat/{id}/sources`, `/conversations`, `/conversations/{id}`, `/memories/search`, `/voice/audio/{id}` | Query string |

- Missing: the default persona. Unknown or empty: `404`. Different values in the query and the body: `400`.
- Responses that carry a `persona_id` name the persona that answered. WAV responses carry `X-Mother-AI-Persona` next to the `X-Mother-AI-Generated*` headers.
- A cloning backend is refused with `400` for a persona without a reference clip. The GPU server would otherwise answer in whichever voice it has loaded. `mother` is exempt, for older setups.

## Operating commands (PowerShell, from the repository root)

```powershell
$env:PYTHONPATH="backend"
```

### 1. Stage the Kaggle uploads
```powershell
python -m app.ingestion.subset_selector --persona mother --mode all `
  --source-dir data/intermediate/normalized_audio/calls/<mother-folder>

python -m app.ingestion.subset_selector --persona sister --mode mixed `
  --source-dir data/intermediate/normalized_audio/calls/<sister-folder> `
  --raw-mp3-dir data/raw/audio/calls/<sister-folder> `
  --long-min-minutes 15 --diverse-count 110
```
Output: `data/intermediate/kaggle_upload/<persona>/` with the WAVs, `selection_manifest.json`, `selection_summary.json` (counts only), and `persona.json`.

- `mixed` takes every unflagged call of at least `--long-min-minutes`, plus `--diverse-count` unflagged calls of a minute or more whose raw MP3 is under `--max-mp3-mb` (1), spread evenly over the months. `--seed` (42) makes it repeatable.
- `--include-short-wav N` adds N WAVs under 1 MB. `--part-size-gb G` splits the upload into `part_01/`, `part_02/`, and so on.
- WAVs are hardlinks, so they use no extra disk space. **A hardlink is the same file as its source: do not edit staged WAVs.** Use `--link-mode copy` for real copies.
- `--overwrite` replaces only files that an earlier run staged. `.zip` files in the source folder are ignored.
- The file names contain phone numbers, so keep the Kaggle datasets private.

### 2. Transcribe on Kaggle
Upload each folder as its own **private** dataset. In [notebook 02](../notebooks/02_batch_transcription.ipynb) set `PERSONA_ID` in the first code cell. Results go to `/kaggle/working/transcripts_<persona>/`; download them to `data/intermediate/transcripts/<persona>/`.

`persona.json` stops the notebook from transcribing one person's calls as the other's. Before continuing in a new Kaggle session, put `batch_transcripts.jsonl` and `batch_progress.json` back into `/kaggle/working/transcripts_<persona>/`; otherwise conversation IDs start again and clash.

### 3. Verify in the Audio Validator
```powershell
python tools/audio_validator/app.py --persona mother
python tools/audio_validator/app.py --persona sister --port 8011
```
Name anyone who is not one of the two usual speakers with their own label (for example `other`), so they do not enter the persona's turns or voice clips. Only verified turns are exported.

### 4. WhatsApp
The parser reads every `.txt` in the folder, so keep one persona's chats per folder.
```powershell
python -m app.ingestion.text_processor --raw-text data/raw/text/whatsapp --out-dir data/curated/sister `
  --primary-speaker sister --primary-name "<exact sender name>" `
  --counterpart-speaker brother --counterpart-name "<your exact sender name>"
```

### 5. Export transcripts and voice clips
```powershell
foreach ($p in "mother", "sister") {
  $in = "data/intermediate/transcripts/$p/batch_transcripts_verified.jsonl"
  python -m app.ingestion.transcript_exporter --input $in --out-dir data/curated/$p --overwrite
  python -m app.voice.dataset_exporter --input $in --out-dir data/curated/$p --speaker $p --overwrite
}
```
Reference clips are named `<speaker>_ref_NN.wav`; the API only uses clips with the persona's own name. `--ref-prefix` changes the name.

### 6. Load
```powershell
python -m app.memory.loader --persona mother --recreate-collection
python -m app.memory.loader --persona sister
```
`--curated-dir`, `--mongodb-db`, and `--collection` still override the persona, but the loader refuses another persona's folder, database, or collection.

**Before loading new Mom transcripts over old ones**, remove the old turns. A new batch reuses IDs such as `batch_conv_0001` for different calls, and the loader updates records without deleting old ones, so turns of two calls would mix. This deletes the loaded conversations of `mother` (not the files or the chat history):
```powershell
docker exec mother-ai-mongodb mongosh --quiet mother_ai --eval "db.conversations.deleteMany({}); db.segments.deleteMany({})"
```

### 7. Voice
In [notebook 03](../notebooks/03_tts_voice_evaluation.ipynb) set `PERSONA_ID`, then follow [phase-4-voice-synthesis.md](phase-4-voice-synthesis.md). One running GPU server can serve both personas, because the backend sends the right clip with each request.

## Adding a persona
1. Add an entry to `personas.yaml` with its own database, collection, and folders.
2. Add its personality file next to `sister.yaml`.
3. If it is a new kind of relative, extend the "are you my ...?" and "I am your ..." patterns in `personality.py` and `response_validator.py`, so the assistant never claims to be that person.

## Safeguards
- The assistant always says it is an AI and not the person, and replies and audio stay marked as AI-generated in the API and saved data. The UI shows no label on each reply; the start screen says it is an AI.
- `personas.yaml` and the personality files are tracked in Git: no real names, numbers, or quotes.
- `data/archive/` is gitignored like the other data folders.

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_multi_persona.py backend/tests/test_subset_selector.py -v
```
`backend/tests/conftest.py` keeps all backend tests away from `.env`, the live databases, and the real voice clips.
