---
name: doc-on-change
description: >-
  Requires creating or updating project documentation immediately after every code
  change, implementation, flow change, bug fix, refactor, API or schema update,
  CLI/config/env change, tool update, or notebook edit in the Mother AI repository
  (d:\1\python\project-tree). Always activate this skill whenever making any
  change to source code, workflows, tools, notebooks, or configuration in this
  project.
---

# Documentation After Every Change (`Mother AI`)

Whenever you implement a feature, fix a bug, refactor behavior, alter a data or
runtime flow, or change any API, schema, CLI flag, config/env variable, tool, or
notebook in this repository, **create or update the corresponding documentation
immediately after the code change** — before finishing your reply, starting the
next task, or committing.

Never defer documentation to a follow-up step or leave docs contradicting the
code.

## 1. Documentation Map (Where to Create or Update)

Match every changed path to its documentation target. If a change spans
multiple areas, update every affected doc in the same turn.

| Code / Area Changed | Documentation to Update (or Create) |
| :--- | :--- |
| `backend/app/core/`, `backend/app/main.py`, `docker/`, `.env.example`, `backend/requirements-core.txt` | `docs/phase-0-setup.md` and `README.md` (setup/env vars/run commands) |
| `backend/app/ingestion/` | `docs/phase-1-dataset-audio.md`, `docs/phase-1-step-by-step.md`, and `README.md` (Phase 1 section) |
| `backend/app/memory/`, `backend/app/database/`, `backend/app/api/v1/conversations.py`, `backend/app/api/v1/memories.py`, `backend/app/schemas/memory.py` | `docs/phase-2-memory-rag.md` and `README.md` (Phase 2 section) |
| `backend/app/intelligence/` | `docs/phase-3-llm-personality.md` and `README.md` (Phase 3 section) |
| `backend/app/voice/`, `backend/app/api/v1/voice.py`, `backend/app/schemas/voice.py` | `docs/phase-4-voice.md`, `docs/phase-4-voice-synthesis.md`, `docs/phase-4-step-by-step.md`, and `README.md` (Phase 4 section) |
| `frontend/` (Phase 5 Angular UI) | `docs/phase-5-angular-ui.md` and `README.md` (Phase 5 section) |
| `training/` (Phase 6 experiments / fine-tuning) | `docs/phase-6-finetuning-eval.md` and `README.md` (Phase 6 section) |
| `tools/audio_validator/` | `tools/audio_validator/README.md` (and `README.md` / `docs/phase-1-dataset-audio.md` if workflow or CLI flags changed) |
| `notebooks/*.ipynb` | `notebooks/README.md` (and the matching `docs/phase-*.md` and `README.md` section if inputs, outputs, models, or run steps changed) |
| `.github/workflows/` | `README.md` (if CI checks or branch rules affecting contributors changed) |
| Architecture, cross-module flow, or phase status | `docs/README.md` **and** `README.md` (keep both status tables identical) |
| **Brand-new module, tool, notebook, or standalone flow** with no existing doc | **Create a new doc** under `docs/<area>.md` (or `tools/<tool>/README.md`) and link it from `docs/README.md` and/or `README.md` |

## 2. Immediate Workflow (Execute Right After Code Changes)

1. **Identify what changed** — list every modified behavior, flow step, file,
   endpoint, schema field, CLI flag, env var, default value, safeguard, input,
   or output.
2. **Update or create the doc(s) right away** — do not wait until the end of a
   multi-feature session. Use the map above.
3. **Document concrete, verified facts**:
   - **What changed & why:** brief summary of the new or updated behavior.
   - **Flow updates:** whenever control flow, data flow, fallback order, or
     module boundaries change, update (or add) the Mermaid diagram
     (`flowchart LR`/`TD` or `sequenceDiagram`) and numbered steps. Quote node
     labels containing parentheses or brackets.
   - **Interfaces:** updated API endpoints, HTTP status codes, headers, request
     and response fields, CLI flags, and `.env` / config variables with defaults.
   - **Operating commands:** exact PowerShell commands, required inputs,
     expected output paths, and a quick verification check.
   - **Safeguards & edge cases:** privacy constraints, read-only rules
     (`data/raw/`), AI-generated labelling, error handling, and failure modes.
   - **Status consistency:** if a phase or milestone status changes, update the
     status tables in both `README.md` and `docs/README.md`.
4. **Creating a new doc? Include these minimum sections:**
   - Purpose & scope
   - Flow diagram (Mermaid) when there are 2+ steps or components
   - Inputs, outputs, and configuration / environment variables
   - Exact PowerShell run & verification commands (including `pytest` command)
   - Safeguards / privacy notes
   - Links to related docs (and add an inbound link from `docs/README.md` or
     `README.md`)

## 3. Rules & Guardrails

- **Privacy first:** Never put real personal transcripts, names/messages from
  exports, audio paths containing private filenames, `.env` values, API tokens,
  or private tunnel URLs into documentation. Use placeholders or synthetic
  examples only.
- **Accuracy over speculation:** Document only behavior actually implemented in
  the codebase. Explicitly label planned or placeholder behavior as planned or
  placeholder (do not present unbuilt features as complete).
- **Minimal, targeted edits:** Keep docs concise and match each file's existing
  structure, heading style, and Markdown conventions.
- **No silent skips:** Only skip a doc edit for purely non-behavioral edits
  (e.g., whitespace formatting, typo in a comment, or test-only cleanup that
  does not change coverage policy or commands). When skipping, explicitly state
  in your final response why no documentation update was required.

## 4. Verification Checklist (Before Finishing)

1. Run `git status --short` and `git diff --stat` to confirm documentation edits
   appear alongside the code changes (and no files under `data/` or `.env` are
   tracked).
2. Double-check that every CLI command, flag, env var, endpoint path, schema
   field, and default value written in the doc matches the code you just edited.
3. Verify any new or edited relative Markdown links resolve to existing files in
   the repository:
   ```powershell
   @(git diff --name-only -- '*.md'; git ls-files --others --exclude-standard -- '*.md') |
     Where-Object { $_ } | Sort-Object -Unique | ForEach-Object {
     $doc = $_
     $dir = Split-Path -Parent (Join-Path (Get-Location) $doc)
     Select-String -Path $doc -Pattern '\[[^\]]+\]\(([^)#]+)(#[^)]*)?\)' -AllMatches |
       ForEach-Object { $_.Matches } |
       ForEach-Object {
         $target = $_.Groups[1].Value
         if ($target -notmatch '^(https?|mailto|file):' -and -not (Test-Path (Join-Path $dir $target))) {
           Write-Warning "Broken link in ${doc}: ${target}"
         }
       }
   }
   ```
4. If the change was a phase milestone, also complete the checks in
   `.agents/skills/mother-ai-phase/SKILL.md`.
5. Mention which documentation file(s) were created or updated in your final
   response.
