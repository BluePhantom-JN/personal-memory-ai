---
name: session-summary
description: Maintain a concise rolling project summary instead of relying on full chat history. Use at task boundaries, before switching contexts, or when wrapping up a session.
---

# Rolling Summary Skill

1. Read `memory/project-summary.md` and `memory/handoff.md` before starting work (skip full transcripts).
2. After completing a subtask or hitting a major error/fix, update `memory/handoff.md` and append any permanent choice to `memory/decisions.md`.
3. Keep each file short and scannable:
   - **Keep:** goals, constraints, interfaces/contracts, key file paths, verified fixes, exact next step.
   - **Drop:** raw stack traces, superseded diffs, dead-end retries, repeated explanations.
4. If a detail is missing or ambiguous, cite the exact file to inspect rather than guessing.

## Memory Files

- `memory/project-summary.md` — stable snapshot: goals, constraints, phase status, interfaces/contracts, and key paths.
- `memory/handoff.md` — rolling state for the next session: current branch, dirty tree notes, verified state, open items, and exact next step.
- `memory/decisions.md` — append-only log of permanent architectural, workflow, and data-policy choices.

## Privacy & Hygiene

- Files under `memory/` are tracked in Git. Never record raw transcripts, personal names/messages from exports, private filenames under `data/`, `.env` values, API tokens, Google Drive file IDs, or private tunnel URLs.
- Update `memory/project-summary.md` and `memory/handoff.md` in place so they stay short and scannable.
- Confirm no broken links or unintended tracked files (`git status --short`) before wrapping up.
