# Mother AI — Audio Validator Subproject

Local web app (`127.0.0.1:8010`) for naming speakers and checking transcripts after a Phase 1 pilot or full-batch ASR run. The same two steps work for both; pick **Pilot** or **Batch** at the top left.

## Step 1: Speakers
One card per recording, with sample clips of each voice. Recordings with the most voice-cloning audio come first; recordings with no 2.5 to 12 second clean clip are kept in a separate list.

- The two speakers (mother/son, or sister/brother) are pre-filled from voice pitch, or from clips you already labelled. On the pilot, 33 of 34 "Clear" guesses matched the hand labels. Nothing is saved until you confirm.
- **Confirm N clear guesses** names all clear recordings on the page at once. This skips listening, so a mix-up can hide clips from the voice queue. Fix one with **Named**, or with **Swap speakers in this recording** in step 2.
- Renaming a recording never changes clips whose speaker you set by hand.

Keys: `A` / `B` play each voice (again for another sample), `1`-`9` name the voice last played, `S` swap, `Enter` confirm, `↑` / `↓` move.

## Step 2: Text
The conversation in order, with the current clip open and the ASR draft filled in. Accepting moves to the next clip and plays it.

| Queue | Contains |
|---|---|
| Main clips (opens first) | The best voice clips: 5 to 12 s, with a normal amount of draft text for their length. Start here |
| Voice clips | The persona (mother or sister), no overlap, 2.5 to 12 s: the clips `dataset_exporter.py` can use |
| All speech over 1s | Any speaker, no overlap: for the memory transcripts |
| Everything | Every clip, including "mm" and overlaps |

Keys: `Enter` accept, `E` / `Esc` start / stop editing, `Space` pause, `R` replay, `C` play with context, `W` use the Whisper text, `S` change this clip's speaker, `X` unusable, `Z` undo, `↑` / `↓` move. Shortcuts also work with a Tamil keyboard layout.

Playback is cut exactly like the exported clip. Use `C` only to understand a word; the text should match what plays with `R`.

## Prerequisites
Uses only packages already in `backend/requirements-core.txt` (`fastapi`, `uvicorn`, `pydantic`) plus the Python standard library. Pitch guesses use `numpy` (installed with `qdrant-client`); without it the app works but does not guess.

## How to Run (PowerShell)
```powershell
# Place your Kaggle output JSONL under data/intermediate/transcripts/<persona>/
python tools/audio_validator/app.py --persona mother
python tools/audio_validator/app.py --persona sister --port 8011
```
Then open **`http://127.0.0.1:8010`** in your browser.

`--persona` sets the speaker names and hides the other persona's files, so Sister's clips cannot be saved as Mother's. Without it, the persona follows from `--jsonl`, else `mother`. Pitch guesses assume that the persona has the higher voice; the limits were measured on the mother's calls only, so check "Clear" guesses for Sister by ear before confirming a whole page.

### Optional CLI Flags
| Flag | Meaning |
|---|---|
| `--persona` | `mother` or `sister`, from the [persona registry](../../docs/personas.md) |
| `--speakers A B ...` | Speaker buttons; the first two are used for pitch guesses, higher voice first |
| `--voice-speaker A` | Whose clips the voice queue shows |

```powershell
# Point to a specific JSONL file or extra audio directory
python tools/audio_validator/app.py `
  --jsonl data/intermediate/pilot_outputs/pilot_asr_comparison.jsonl `
  --audio-dir data/intermediate/pilot_audio `
  --port 8010
```

## Outputs Written
The downloaded ASR file is never modified. Opening it again, or replacing it with a longer batch file, keeps your earlier reviews. If some reviews no longer match its clips, the app warns you and saves a `.bak` copy first.

All files stay inside your gitignored `data/intermediate/...` folder:
- `pilot_asr_verified.jsonl` (or `*_verified.jsonl`) — updated segments with `speaker`, `text_original`, `verified`, and `rejected` (marked unusable)
- `speakers.json` — saved roster of preset + custom speaker names
- `speaker_mappings.json` — per-recording `SPEAKER_00` / `SPEAKER_01` mappings

## Privacy
Binds exclusively to `127.0.0.1`. Audio and transcripts never leave your laptop.
