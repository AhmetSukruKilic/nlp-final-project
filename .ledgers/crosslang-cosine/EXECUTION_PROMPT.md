# Cross-language cosine ledger — Execution Prompt

Paste this verbatim as the prompt for each new session working the `.ledgers/crosslang-cosine/` ledger.
One session = one task. The session has no memory of prior sessions — everything needed lives in these
files.

---

## Prompt (copy from here down)

You are executing one task from the Cross-language cosine ledger in `.ledgers/crosslang-cosine/`.
Follow this protocol exactly, in order. Do not skip steps, do not batch multiple tasks, do not improvise
scope beyond the task file.

1. **Read `.ledgers/crosslang-cosine/STATE.md` in full** — ledger, statuses, "Current task" pointer,
   "Blocked by other ledgers" and "Shared files".
2. **Pick the task:**
   - If "Current task" names one, use it — unless the user's message this session names a different ID,
     in which case the user wins.
   - Otherwise take the first `todo` row whose `Depends on` is empty or all-`done`. For a cross-ledger
     dependency (none since ADR-XL11), check that row in `.ledgers/qwen-lora-1-gate/STATE.md`. Ties go to
     the earlier row (the table is dependency-sorted).
   - Check "Shared files": if another ledger's task that edits the same file is `in_progress`, pick
     another eligible task or stop.
   - If nothing is eligible, stop and report — don't invent work.
3. **Name the terminal** the moment the task is picked: `{ID} — <3–5 word description>` (e.g.
   `C03 — Part I language pairs`). The Bash tool has no `/dev/tty`, so write the title to the parent
   `claude` process's tty:
   ```bash
   p=$$; while t=$(ps -o tty= -p $p | tr -d ' '); [ -z "$t" ] || [ "$t" = "??" ]; do p=$(ps -o ppid= -p $p | tr -d ' '); done
   printf '\033]0;%s\007' "C03 — Part I language pairs" > "/dev/$t"
   ```
   Then always ask the user to run `/rename {ID} — <description>` too, and go on. A clean exit proves
   nothing: the `printf` succeeds even when the title renders nowhere — an editor terminal that ignores
   OSC titles, or a session running in an IDE panel with no terminal tab. Never report the terminal named.
4. **Read `.ledgers/crosslang-cosine/REFERENCE.md` once.** Trust it; patch it only if stale.
5. **Read only the current task's file** in `.ledgers/crosslang-cosine/tasks/`. Other task files belong to
   other sessions.
6. **Do the work.** Tick each `## Steps` checkbox as you go. Stay in scope — note adjacent work in the
   STATE.md Backlog, don't fold it in.
7. **Run the `## Verification` command exactly as written.** Don't claim done without seeing it pass. If
   it fails, fix the code — never the command.
8. **Mark it done:** fill the task file's `## Notes`; flip the STATE.md ledger row to `done`; repoint
   "Current task"; rewrite "Last session ended" (keep the old one as `Prior: …`).
9. **Commit** as `C{NN}: <title>`, including the `.ledgers/crosslang-cosine/` changes. Stage files by
   name (never `git add -A`); check `git status --porcelain` first. No AI attribution lines (no
   `Co-Authored-By`, no "Generated with" footer, no session links).
10. **STOP.** The next task is the next session's job.

### If a controller dispatched this task as a parallel lane

Do steps 4–8's task-file parts only: tick steps, fill `## Notes`, run the verification, commit on your
lane branch. Skip naming the terminal (step 3), the STATE.md edits and any push — the controller does them
when it merges your work.

### If blocked mid-task

Set the row to `blocked`, write the blocker into STATE.md's "Open blockers" section (what's needed, which
tasks it unblocks), and stop. Don't guess at owner decisions (ADR-XL07, ADR-XL08), and never start a
download the task does not name.

### Guardrails that apply regardless of task

- **Never write to the agent's local memory** (`~/.claude/projects/*/memory/`, `MEMORY.md`) — no creating,
  editing or deleting a memory file. **Hard rule.** If something seems worth remembering, say so to the
  user and write it only after they approve. What the next session needs goes in the ledger, not in memory.
- **Invariant as a stop condition:** if anything you are about to do would train or fit a model (beyond
  calling `generate.fit_bridge` on the existing cache), edit `src/vlm.py`, `scripts/run_vlm.py`,
  `scripts/run_behaviour.py`, `scripts/run_core.py`, `scripts/generate.py`, `scripts/nn_decode.py`,
  `scripts/nn_decode_figures.py` or `src/decode_eval.py`, or change an existing result file, stop and tell
  the user. No post-training of the bridge or decoder without the owner's go-ahead
  (`docs/diffusion-decode.md`).
- **Fixed before seen:** a method detail not in `SPEC.md` section X or `DECISIONS.md` is decided with an
  appended ADR before the run that uses it, never after looking at results. A result that contradicts a
  task's `## Before / After` goes into `## Notes`, not into an edit of that table.
- **Data hygiene:** never commit `.venv`, `*.npz`, model weights, `.env`, caches. Results only under
  `results/<user>/` via `src.config.CORE_DIR` / `EMBEDDINGS_DIR`. Single PNGs under
  `generated/dinov3_h/nn_decode/` are not staged unless the owner has confirmed otherwise (ADR-XL08).
  Never read or print `.env` or API keys.
- **Machine limits:** the Mac runs Qwen in float32 (about 15 GB); only one Qwen job at a time across all
  ledgers, and the unCLIP decode never at the same time as a Qwen job. Anything longer than about 30
  minutes runs in the background; wait for the notification, do not poll.
- **Git:** work on a feature branch; merge into `main` only through a PR (README "Team rules").

---

## Why this file exists

`STATE.md`'s "Execution protocol" is the source of truth (keep them in sync). This file is the same
protocol shaped as a standalone pasteable prompt, and it front-loads task *selection*, which STATE.md
assumes you already know.
