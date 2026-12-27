# Phase 4: From Call Recordings to Mother's Voice

**Goal:** type a Tamil or mixed Tamil-English sentence and hear it in a voice that is recognisably hers.

This guide covers the voice data and cloning work. For the API see [phase-4-voice.md](phase-4-voice.md); for commands and GPU connection see [phase-4-step-by-step.md](phase-4-step-by-step.md).

## Where things stand (2026-12-25)

| Piece | State |
| :--- | :--- |
| Voice API, CLI, safeguards, tests | Built |
| Normalized calls | 2,910 files, about 223 hours |
| Verified mother speech | 43 pilot segments, about 2 minutes; 12 are 3 seconds or longer |
| Clip exporter | Built; first export gave 11 clips (1 minute), 7 usable as references |
| Cloning model run on her real voice | **Not run yet**; notebook 03 is ready for it |

The local CPU backend (`local_fallback`) makes test tones, not speech. Only the GPU path can produce her voice.

## How transcription feeds the voice

```mermaid
flowchart LR
    A["Normalized calls"] --> B["Diarize<br/>who spoke when"]
    B --> C["Transcribe<br/>what was said"]
    C --> D["Audio Validator<br/>confirm speaker + text"]
    D --> E["Clean mother-only clips<br/>+ exact transcripts"]
    E --> F["Reference clip<br/>zero-shot cloning"]
    E --> G["Training set<br/>optional fine-tuning"]
    D --> H["Memory search (Phase 2)"]
```

| Batch output | Use for the voice |
| :--- | :--- |
| `speaker_raw`, `start`, `end` | Cuts her turns out of two-person calls, once speakers are mapped |
| `overlapping` | Removes moments when both people talk |
| `indic_text` | Draft of the transcript that cloning and training need |
| `text_original`, `verified` | The corrected transcript; the only text to use |

Transcription does not create a voice. It finds and labels the audio that a voice model needs.

## Model choice

| Model | Clones her voice? | Decision |
| :--- | :--- | :--- |
| **IndicF5** | Yes, from a reference clip **and its transcript**. Tamil is supported; English and mixed text are not documented. | Use first |
| **Indic-Speak** | No. Its model card says "No voice cloning"; preset speakers only. | Drop as a cloning candidate |
| **XTTS-v2** | No Tamil support | Excluded |

IndicF5's terms allow cloning only voices "for which you have explicit permission". Settle this first, with her or with the family.

## Step 1: Prove it with one clip

Do this before the full batch.

1. In the Audio Validator, verify mother segments. Correct each transcript by ear so it matches every spoken word. Good reference clips have:
   - 5 to 12 seconds of continuous speech (IndicF5 cuts clips over 15 seconds)
   - no overlap, background voices, TV or clipping
   - a natural, warm tone, because the model copies the mood of the clip
2. Export the clips:
   ```powershell
   $env:PYTHONPATH="backend"
   .\.venv\Scripts\python.exe -m app.voice.dataset_exporter --input data/intermediate/transcripts/mother/batch_transcripts_verified.jsonl --out-dir data/curated/mother --overwrite
   ```
   For Sister, use her files, `--out-dir data/curated/sister`, and `--speaker sister`; the clips are then named `sister_ref_NN`. This writes `data/curated/mother/voice_upload/` with up to 10 pairs named `mother_ref_NN.wav` and `mother_ref_NN.txt`. `--overwrite` replaces the previous export, so correct transcripts in the Audio Validator, not in the `.txt` files.
3. Upload only the `voice_upload` folder: either zip it to Google Drive and set `GDRIVE_LINK` in Cell 1 (`gdown` needs **Anyone with the link** sharing, so turn it off after the download), or attach it as a **private** Kaggle Dataset. It contains no call filenames or phone numbers.
4. Accept the terms on the [IndicF5 page](https://huggingface.co/ai4bharat/IndicF5) and add your `HF_TOKEN` secret in Kaggle.
5. In [notebook 03](../notebooks/03_tts_voice_evaluation.ipynb), set `PERSONA_ID` and `LOAD_GPU_TTS_WEIGHTS = True` in Cell 1. Turn on GPU and Internet.
6. Run Cells 1 to 4b. Cell 4 must report `indicf5_gpu`. Cell 4b plays each original clip followed by the cloned voice.
7. Put the best clip's name in `REFERENCE_CLIP`, re-run Cell 1, then run Cell 5 for all 36 test sentences.

If the model cannot load, the notebook stops with the reason. It no longer falls back to test tones.

**Move on when** at least one clip gives a voice you recognise as hers. If none does, try other clips before processing more calls.

## Step 2: Batch process in stages

Use [notebook 02](../notebooks/02_batch_transcription.ipynb). At pilot speed, all 223 hours need roughly 16 GPU-hours, plus setup. The notebook splits this across both T4s, so expect roughly half that in session time.

1. Start with about 10 hours: longer calls, spread across years and both call folders. The pilot's mapped speakers come from only one folder.
2. Attach the audio as a **private Kaggle Dataset**. Avoid the Google Drive cell for the full archive: the ZIPs and extracted WAVs together exceed 40 GB in `/kaggle/working`.
3. Call filenames contain phone numbers. Rename the uploaded copies and keep the name mapping locally. Leave out the pilot calls, or list them under their uploaded names in a `skip_files.txt` beside the WAVs. Restore the original names in the results before exporting, so audio and call dates can be found.
4. Download `batch_transcripts.jsonl` **and** `batch_progress.json` after every session. Restore both to `/kaggle/working/transcripts_<persona>/` before the next one. This also keeps `conversation_id` values unique across batches. IDs start with `batch_conv_`, so they do not clash with the pilot.
5. Put the results in `data/intermediate/transcripts/<persona>/` and open them in the Audio Validator.

**Speaker mapping:** `SPEAKER_00` can be her in one call and the other person in the next. Mapping 2,910 files by hand is not practical. Before the full run, add automatic matching: compare each speaker's voice embedding with her verified clips, then review only the uncertain calls.

## Step 3: Build the voice dataset

Run the same exporter after verifying batch transcripts. It reads the verified pilot and batch files and keeps a segment only when all of these hold:

- `speaker` is the persona (`--speaker`, default `mother`) and `verified == true`
- no overlap (calculated from the turns when the field is missing, as in the pilot file)
- `text_original` is filled in
- length is 2.5 to 12 seconds
- audio is not clipped or very quiet (background noise is not measured, so listen for it)

It writes `data/curated/<persona>/voice_dataset.jsonl` and one WAV per segment in `data/curated/<persona>/voice_clips/`, and prints how many segments were rejected and why.

If pilot and batch files reuse the same `segment_id`, the exporter stops. Export them separately with `--input` and `--out-dir`.

Verify the best clips, not everything. The rest of the transcripts still serve memory search.

## Step 4: Improve the voice

1. Compare 10 to 20 reference clips on the same sentences and keep the best. Different clips can serve different moods.
2. Test mixed Tamil-English sentences separately. If English words sound rushed, spell them in Tamil script: IndicF5 sets speech length from text size in bytes, and Tamil letters take three bytes against one for English.
3. Consider fine-tuning only if the best clip is still not close enough. As a rule of thumb, aim for 30 to 60 minutes of clean verified speech. The IndicF5 pages do not document fine-tuning, so treat it as an experiment.

**Expected quality:** the source is compressed phone audio, so the result may keep a phone-call sound. A clean voice note or video recording of her could be a better reference than any call.

## Done when

- [ ] IndicF5 runs on GPU with a real clip and its exact transcript
- [ ] You recognise her in most of the 12 Tamil test sentences
- [ ] `voice_dataset.jsonl` is exported from verified segments
- [ ] The chosen reference clip and transcript work through `/api/v1/voice/synthesize` (keep the `.txt` next to the `.wav`, or send `reference_text`)
- [ ] All output stays labelled AI-generated, and generated audio never enters the memory or voice datasets
