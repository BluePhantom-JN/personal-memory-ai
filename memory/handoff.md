# Handoff: Current State and Next Step

Last checked: 2026-12-31, branch `feat/search-tuning`, cut from `main` at `f1797ab`. Update this file in place when a task ends.

## State
| | `mother` | `sister` |
| :--- | :--- | :--- |
| Verified call turns, loaded in MongoDB | 16,475 | 90,376, plus 5,316 WhatsApp |
| Conversations | 626 | 310 |
| Search chunks in Qdrant | 3,193 | 19,077 |
| Voice clips | 382 (40 min) | 6,554 (443 min) |
| Reference clips in `voice_upload/` | 10 | 7 |
| Hand-written `memories.jsonl` | none | none |
| Search test on real data | 187 questions in 2 files | 177 questions in 2 files |

- **Mother's search (31 Dec, 93 held-back questions, hybrid):** Tanglish Recall@5 went from 0.16 to 0.88 with the new converter. The relevance cutoffs then reject 7 of 7 off-topic questions, 8 of 12 events that never happened and 1 of 11 small-talk messages, but also hide some right answers: Recall@5 with them is Tamil 0.88, Tanglish 0.76, English 0.46 (without them 0.92, 0.88, 0.62). A search takes about 0.75 s, at most 1.1 s in the sample.
- **Sister's search (31 Dec, 88 held-back questions, hybrid):** Tanglish questions about calls went from Recall@5 0.07 to 0.79; WhatsApp from 0.95 to 0.80, because both versions are searched. With the cutoffs: Tamil 1.0, Tanglish calls 0.71, WhatsApp 0.80, English 0.29; 4 of 8 false events, 6 of 7 off-topic and 0 of 11 small-talk messages rejected. Groups are small (8-20 questions). WhatsApp questions were made by a script from the messages' own words, so they are easier than real ones.
- **Speed for sister:** a full Tanglish search takes 0.92 s (median of 10); the slowest took 2.4 s, over the 2 s limit.
- **Test files (both personas):** `<persona>_tune_test.jsonl` is for tuning; `<persona>_heldout_test.jsonl` is only for final checks. The user has not yet confirmed that the `never_happened` events really never happened.
- **To use the new search in Docker,** rebuild the backend image.
- **Persona speech habits (31 Dec):** `sister` says "na"; `mother` is stricter and ends replies with `USER_NAME` from `.env`. Checked with a few live replies only; rebuild the backend image to use them.
- **Chat:** companion mode was merged on 31 Dec and has no evaluation report. The saved chat reports are from 26 Dec, before it.
- **Chat screen (31 Dec):** redesigned like a messaging app (contact list, bubbles, times, typing indicator) on branch `feat/chat-ui`, cut from `feat/search-tuning`. Replies carry no "AI-generated" label; the start screen still says it is an AI.
- **One-command start:** Compose now runs MongoDB, Qdrant, backend and UI. Checked on 31 Dec: health, UI, personas and memory search (first search about 27 s while `bge-m3` loads). A Gemini chat message was not tested.
- **Public link for testing:** the Compose `share` profile puts a password page and a Cloudflare quick tunnel in front of the UI ([README](../README.md)). It was opened on 31 Dec; stop `tunnel` and `share` when testing ends.
- **Notebook 03** uses ngrok by default, with an optional fixed `NGROK_DOMAIN`. The setting was checked against the ngrok agent, but no live tunnel was run.
- **Tests:** frontend 36 of 36 pass. Backend 233 of 233 pass (1 Jan 2027) with `VOICE_TTS_COLAB_URL` set to empty; see problem 1.
- **Reference clip per persona (1 Jan 2027):** `VOICE_REFERENCE_CLIPS` in `.env` picks each persona's clip ([personas.md](../docs/personas.md)). In use in Docker; live cloning worked on 1 Jan for `mother`.
- **Mother's reference clips (1 Jan 2027):** replaced with 10 picked by audio measurements, not by ear; the user still has to choose the best. Old set: `data/archive/mother_refs_before_20270101/`. Samples: `data/intermediate/voice_compare/mother_20270101/`. Running `dataset_exporter --overwrite` for mother replaces the new set, because it picks by length only.
- **Stack document (1 Jan 2027):** [Mother AI stack internals](../reports/Mother%20AI%20stack%20internals.md) explains MongoDB, Qdrant, BGE-M3, STT and TTS from the code. Research notes are in `research_notes/`. Neither folder is committed yet.

## Known problems
1. **Three backend tests fail while `VOICE_TTS_COLAB_URL` in `.env` is a dead address.** They start command-line tools that read the real `.env`; `conftest.py` only shields code in the test process. They pass with the setting empty. Affected: `test_progress_bars.py` (1), `test_voice_engine.py` (2).
2. **Cloned voice depends on a notebook started by hand.** The user reported it working on 1 Jan 2027. When Kaggle stops, voice fails until the notebook runs again.
3. **"Verified" probably does not mean checked by ear.** Sister's three files went from 0 to about 90,000 verified after the 28 Dec backup; mother's went from 122 to 16,475 the same day. Treat the text as mostly unchecked ASR output.
4. **Microphone chat does not work yet:** `faster-whisper` is not installed, in `.venv` or in the backend image.
5. `POST /chat/voice` takes no `session_id`, so voice turns are not part of the typed chat.
6. No endpoint serves the original call audio, so sources cannot be played.
7. [after-verification-steps.txt](../docs/after-verification-steps.txt) has useful commands, but its "Where things stand" section is out of date.
8. **Companion mode sends unrelated transcript turns to the hosted LLM.** Weak matches stay in the prompt as style examples even when `relevant=false` (`chat_service.py:183-185`).
9. **The remote voice server has no authentication,** and a failed call shows its address in the UI.
10. **A microphone test is not harmless:** with `phase3`, the placeholder sentence is searched, sent to the LLM and saved in `chat_history`.
11. **Text over 512 tokens is cut off before embedding,** because `embeddings.py` passes no `max_length`. How many chunks this affects is not measured.

## Plan, in order
- [ ] **1. Fix the three tests (next step).** Set `VOICE_TTS_COLAB_URL` and the other remote settings to empty in `backend/tests/conftest.py`, so child processes inherit them.
- [ ] **2. Finish search tuning.** Done: test set, Tanglish conversion, relevance check. Next: skip memory search for small talk, then time `bge-reranker-v2-m3` on the top 20. A whole search must stay within 2 s; the user types mostly Tanglish. Targets: Recall@5 0.90 Tamil, 0.80 Tanglish and English, 80% of realistic unanswerable questions rejected.
- [ ] **3. Spot-check the data.** Listen to a random sample for each persona, check speaker and text, and check every reference clip fully.
- [ ] **4. Test sister and companion mode.** Her search test exists (see State). Try small talk, real past events, events that never happened, and "are you real?".
- [ ] **5. Get voice working.** Confirm permission to clone each voice, set up the ngrok domain ([steps](../docs/phase-4-step-by-step.md)), run notebook 03 on Kaggle, update `.env`, and install `faster-whisper` (also add it to `backend/requirements-docker.txt`).
- [ ] **6. Add `session_id` to `/chat/voice`.**
- [ ] **7. Build the Memory Archive screen.** Its search endpoint exists; check that it supports the planned filters.
- [ ] **8. Build the Recording Library screen.** It first needs endpoints to play the original audio and save corrections.
- [ ] **9. Phase 6, optional.** Fix 100-200 test questions, then compare no memory, memory search, and QLoRA.
- [ ] **10. Voice fine-tuning, optional, after step 5.** Only if plain IndicF5 cloning is not close enough; see Options in [project-summary.md](project-summary.md).

## Decisions for the user
- Is it acceptable for private transcript text to go to hosted Gemini, or should chat move to the local model?
- Were the clips marked verified in bulk? If so, how much should be checked by ear?
