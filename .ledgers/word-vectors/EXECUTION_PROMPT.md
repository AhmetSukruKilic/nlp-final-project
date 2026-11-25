# Vision word vectors as a word-embedding model — Execution Prompt

Paste this verbatim as the prompt for each new session working the `.ledgers/word-vectors/` ledger. One
session = one task. The session has no memory of prior sessions — everything needed lives in these files.

---

## Prompt (copy from here down)

You are executing one task from the Vision word vectors ledger in `.ledgers/word-vectors/`.
Follow this protocol exactly, in order. Do not skip steps, do not batch multiple tasks, do not improvise
scope beyond the task file.

1. **Read `.ledgers/word-vectors/STATE.md` in full** — ledger, statuses, the "Current task" pointer, the
   FROZEN contract and the cross-ledger file conflicts.
2. **Pick the task:**
   - If "Current task" names one, use it — unless the user's message this session names a different ID,
     in which case the user wins.
   - Otherwise take the first `todo` row whose `Depends on` is empty or all-`done`. Ties go to the
     earlier row (the table is dependency-sorted).
   - If the `Repo` column names another repo, confirm you're in it before doing anything else.
   - If the task edits a file in STATE.md's "Cross-ledger file conflicts" table, check that no
     qwen-lora or zeroshot-layers task editing that file is `in_progress` (read their STATE.md files);
     if one is, stop and report.
   - If nothing is eligible, stop and report — don't invent work.
3. **Name the terminal** the moment the task is picked: `{ID} — <3–5 word description>` (e.g.
   `W02 — MUSE vocabulary tables`). The Bash tool has no `/dev/tty`, so write the title to the parent
   `claude` process's tty:
   ```bash
   p=$$; while t=$(ps -o tty= -p $p | tr -d ' '); [ -z "$t" ] || [ "$t" = "??" ]; do p=$(ps -o ppid= -p $p | tr -d ' '); done
   printf '\033]0;%s\007' "W02 — MUSE vocabulary tables" > "/dev/$t"
   ```
   Then always ask the user to run `/rename {ID} — <description>` too, and go on. A clean exit proves
   nothing: the `printf` succeeds even when the title renders nowhere — an editor terminal that ignores
   OSC titles, or a session running in an IDE panel with no terminal tab. Never report the terminal named.
4. **Read `.ledgers/word-vectors/REFERENCE.md` once.** Trust it; patch it only if stale.
5. **Read only the current task's file** in `.ledgers/word-vectors/tasks/`. Other task files belong to
   other sessions.
6. **Do the work.** Tick each `## Steps` checkbox as you go. Stay in scope — note adjacent work in the
   STATE.md Backlog, don't fold it in.
7. **Run the `## Verification` command exactly as written.** Don't claim done without seeing it pass. If
   it fails, fix the code — never the command.
8. **Mark it done:** fill the task file's `## Notes`; flip the STATE.md ledger row to `done`; repoint
   "Current task"; rewrite "Last session ended" (keep the old one as `Prior: …`).
9. **Commit** as `W{NN}: <title>`, including the `.ledgers/word-vectors/` file changes. No AI attribution
   lines (no `Co-Authored-By`, no "Generated with" footer, no session links).
10. **STOP.** The next task is the next session's job.

### If a controller dispatched this task as a parallel lane

Do steps 4–8's task-file parts only: tick steps, fill `## Notes`, run the verification, commit on your
lane branch. Skip naming the terminal (step 3), the STATE.md edits and any push — the controller does them
when it merges your work.

### If blocked mid-task

Set the row to `blocked`, write the blocker into STATE.md's "Open blockers" section (what's needed, which
tasks it unblocks), and stop. Don't guess at an owner decision (a proposed ADR, the A3 split with the
A1/A2 plan, the MUSE licence question).

### Guardrails that apply regardless of task

- **Never write to the agent's local memory** (`~/.claude/projects/*/memory/`, `MEMORY.md`) — no creating,
  editing or deleting a memory file. **Hard rule.** If something seems worth remembering, say so to the
  user and write it only after they approve. What the next session needs goes in the ledger, not in memory.
- **Invariant as a stop condition:** if you are about to write a sentence claiming a vision model
  translates or reads meaning without the form-only translator and the spelling-similarity split next to
  it, or to change a method detail after seeing its numbers, stop and tell the user.
- **Fixed before seen:** a method detail not in `SPEC.md` Part II or `DECISIONS.md` is decided with an
  appended ADR (and, after W01, a SPEC edit) before the run that uses it, never after looking at results.
  A proposed ADR the owner has not confirmed is not yet fixed: W07, W08, W09 wait for W01.
- **Frozen contract:** do not change the signatures or file names of `src/vocab.py`'s MUSE functions
  (PLAN.md "FROZEN contract") without a superseding ADR and telling the user, because
  `.ledgers/zeroshot-layers/` depends on them.
- **Data hygiene:** never commit `.downloads/`, `*.npz`, fastText vectors, `.venv` or caches; results only
  under your own `results/<user>/`; before every commit, check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged). The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7). Never read or print `.env` or any API key (this ledger needs none).
- **Other ledgers:** never edit a file under `.ledgers/qwen-lora/` or `.ledgers/zeroshot-layers/`. Part I
  code (`scripts/run_core.py`) is not touched; `src/render.py` changes only in W03, pinned byte-for-byte.
- **Machine limits:** DINOv3-H runs about 7 images per second here; anything longer than about 30 minutes
  runs in the background with a log under `results/<user>/logs/`.
- **Git:** work on a feature branch; merge into `main` only through a PR (README "Team rules"). Never
  push to or merge into `main` directly.

---

## Why this file exists

`STATE.md`'s "Execution protocol" is the source of truth (keep them in sync). This file is the same
protocol shaped as a standalone pasteable prompt, and it front-loads task *selection*, which STATE.md
assumes you already know.
