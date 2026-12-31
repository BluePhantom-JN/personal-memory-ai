# Handoff: Current State and Next Step

Last checked: 2026-12-31, branch `feat/docker-full-stack`, cut from `main` at `8c02acf`. Update this file in place when a task ends.

## State
| | `mother` | `sister` |
| :--- | :--- | :--- |
| Verified call turns, loaded in MongoDB | 16,475 | 90,376, plus 5,316 WhatsApp |
| Conversations | 626 | 310 |
| Search chunks in Qdrant | 3,193 | 19,077 |
| Voice clips | 382 (40 min) | 6,554 (443 min) |
| Reference clips in `voice_upload/` | 10 | 7 |
| Hand-written `memories.jsonl` | none | none |
| Search test on real data | 65 questions | none |

- **Mother's search scores (28 Dec):** hybrid Recall@5 0.86, MRR 0.785. **0 of 15 unanswerable questions were rejected.** All 50 answerable questions are Tamil; none are English or mixed.
- **Persona speech habits (31 Dec):** `sister` says "na"; `mother` is stricter and ends replies with `USER_NAME` from `.env`. Checked with a few live replies only; rebuild the backend image to use them.
- **Chat:** companion mode was merged on 31 Dec and has no evaluation report. The saved chat reports are from 26 Dec, before it.
- **Chat screen (31 Dec):** the "AI-generated" label was removed from replies; rebuild the frontend image to see it.
- **One-command start:** Compose now runs MongoDB, Qdrant, backend and UI. Checked on 31 Dec: health, UI, personas and memory search (first search about 27 s while `bge-m3` loads). A Gemini chat message was not tested.
- **Public link for testing:** the Compose `share` profile puts a password page and a Cloudflare quick tunnel in front of the UI ([README](../README.md)). It was opened on 31 Dec; stop `tunnel` and `share` when testing ends.
- **Notebook 03** uses ngrok by default, with an optional fixed `NGROK_DOMAIN`. The setting was checked against the ngrok agent, but no live tunnel was run.
- **Tests:** frontend 32 of 32 pass. Backend 211 of 214 pass; see problem 1.

## Known problems
1. **Three backend tests fail while `VOICE_TTS_COLAB_URL` in `.env` is a dead address.** They start command-line tools that read the real `.env`; `conftest.py` only shields code in the test process. They pass with the setting empty. Affected: `test_progress_bars.py` (1), `test_voice_engine.py` (2).
2. **The voice address is dead**, so cloned voice fails until the notebook runs again and `.env` is updated.
3. **"Verified" probably does not mean checked by ear.** Sister's three files went from 0 to about 90,000 verified after the 28 Dec backup; mother's went from 122 to 16,475 the same day. Treat the text as mostly unchecked ASR output.
4. **Microphone chat does not work yet:** `faster-whisper` is not installed, in `.venv` or in the backend image.
5. `POST /chat/voice` takes no `session_id`, so voice turns are not part of the typed chat.
6. No endpoint serves the original call audio, so sources cannot be played.
7. [after-verification-steps.txt](../docs/after-verification-steps.txt) has useful commands, but its "Where things stand" section is out of date.

## Plan, in order
- [ ] **1. Fix the three tests (next step).** Set `VOICE_TTS_COLAB_URL` and the other remote settings to empty in `backend/tests/conftest.py`, so child processes inherit them.
- [ ] **2. Tune search rejection.** Raise the `RETRIEVAL_MIN_*` scores for `bge_m3` and re-run `app.memory.evaluate`. Target: reject most unanswerable questions while Recall@5 stays near 0.86. Add English and mixed questions.
- [ ] **3. Spot-check the data.** Listen to a random sample for each persona, check speaker and text, and check every reference clip fully.
- [ ] **4. Test sister and companion mode.** Write `sister_retrieval_test.jsonl` and measure it. Try small talk, real past events, events that never happened, and "are you real?".
- [ ] **5. Get voice working.** Confirm permission to clone each voice, set up the ngrok domain ([steps](../docs/phase-4-step-by-step.md)), run notebook 03 on Kaggle, update `.env`, and install `faster-whisper` (also add it to `backend/requirements-docker.txt`).
- [ ] **6. Add `session_id` to `/chat/voice`.**
- [ ] **7. Build the Memory Archive screen.** Its search endpoint exists; check that it supports the planned filters.
- [ ] **8. Build the Recording Library screen.** It first needs endpoints to play the original audio and save corrections.
- [ ] **9. Phase 6, optional.** Fix 100-200 test questions, then compare no memory, memory search, and QLoRA.
- [ ] **10. Voice fine-tuning, optional, after step 5.** Only if plain IndicF5 cloning is not close enough; see Options in [project-summary.md](project-summary.md).

## Decisions for the user
- Is it acceptable for private transcript text to go to hosted Gemini, or should chat move to the local model?
- Were the clips marked verified in bulk? If so, how much should be checked by ear?
