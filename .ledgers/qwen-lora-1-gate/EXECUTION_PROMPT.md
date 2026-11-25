# Qwen LoRA 1 — Baseline and cosine gate — Execution Prompt

Paste this verbatim as the prompt for each new session working the `.ledgers/qwen-lora-1-gate/` ledger. One
session = one task. The session has no memory of prior sessions — everything needed lives in these files.

---

## Prompt (copy from here down)

You are executing one task from the Qwen LoRA 1 — Baseline and cosine gate ledger in `.ledgers/qwen-lora-1-gate/`.
Follow this protocol exactly, in order. Do not skip steps, do not batch multiple tasks, do not improvise
scope beyond the task file.

1. **Read `.ledgers/qwen-lora-1-gate/STATE.md` in full** — ledger, statuses, and the "Current task" pointer.
2. **Pick the task:**
   - If "Current task" names one, use it — unless the user's message this session names a different ID,
     in which case the user wins.
   - Otherwise take the first `todo` row whose `Depends on` is empty or all-`done` (check other
     ledgers' rows in `.ledgers/qwen-lora/STATE.md` for dependencies like `Q06 (2-data)`). Ties go to the
     earlier row (the table is dependency-sorted).
   - If the `Repo` column names another repo, confirm you're in it before doing anything else.
   - If nothing is eligible, stop and report — don't invent work.
3. **Name the terminal** the moment the task is picked: `{ID} — <3–5 word description>` (e.g.
   `Q03 — leakage-proof class split`). The Bash tool has no `/dev/tty`, so write the title to the parent
   `claude` process's tty:
   ```bash
   p=$$; while t=$(ps -o tty= -p $p | tr -d ' '); [ -z "$t" ] || [ "$t" = "??" ]; do p=$(ps -o ppid= -p $p | tr -d ' '); done
   printf '\033]0;%s\007' "Q03 — leakage-proof class split" > "/dev/$t"
   ```
   Then always ask the user to run `/rename {ID} — <description>` too, and go on. A clean exit proves
   nothing: the `printf` succeeds even when the title renders nowhere — an editor terminal that ignores
   OSC titles, or a session running in an IDE panel with no terminal tab. Never report the terminal named.
4. **Read `.ledgers/qwen-lora/REFERENCE.md` once.** Trust it; patch it only if stale.
5. **Read only the current task's file** in `.ledgers/qwen-lora-1-gate/tasks/`. Other task files belong to other
   sessions.
6. **Do the work.** Tick each `## Steps` checkbox as you go. Stay in scope — note adjacent work in the
   STATE.md Backlog, don't fold it in.
7. **Run the `## Verification` command exactly as written.** Don't claim done without seeing it pass. If
   it fails, fix the code — never the command.
8. **Mark it done:** fill the task file's `## Notes`; flip the STATE.md ledger row to `done`; repoint
   "Current task"; rewrite "Last session ended" (keep the old one as `Prior: …`); flip the same row in the umbrella
   index `.ledgers/qwen-lora/STATE.md`.
9. **Commit** as `Q{NN}: <title>`, including the `.ledgers/qwen-lora-1-gate/` and `.ledgers/qwen-lora/STATE.md` changes. No AI attribution
   lines (no `Co-Authored-By`, no "Generated with" footer).
10. **STOP.** The next task is the next session's job.

### If a controller dispatched this task as a parallel lane

Do steps 4–8's task-file parts only: tick steps, fill `## Notes`, run the verification, commit on your
lane branch. Skip naming the terminal (step 3), the STATE.md edits and any push — the controller does them
when it merges your work.

### If blocked mid-task

Set the row to `blocked`, write the blocker into STATE.md's "Open blockers" section (what's needed, which
tasks it unblocks), and stop. Don't guess at credentials, queue names, gateway permission or other
external config the owner owns.

### Guardrails that apply regardless of task

- **Never write to the agent's local memory** (`~/.claude/projects/*/memory/`, `MEMORY.md`) — no creating,
  editing or deleting a memory file. **Hard rule.** If something seems worth remembering, say so to the
  user and write it only after they approve. What the next session needs goes in the ledger, not in memory.
- **Invariant as a stop condition:** if anything you are about to do would put one of the 50 test concepts,
  or French or Japanese, into training data, or would change how base and fine-tuned models are scored,
  stop and tell the user.
- **Never read, print, copy or commit the LLM key** (`NLP_LLM_API_KEY`, `.env`). Never commit model
  weights, adapters, `*.npz` or caches — check `git status --porcelain` before every commit (the
  `verify-data-hygiene` skill was removed on 2026-11-25; ImageNet contact sheets are now committed by
  the owner's choice, PR #7).
- **Fixed before seen:** a method detail not in `SPEC.md` Part F or `DECISIONS.md` is decided with an
  appended ADR before the run that uses it, never after looking at results.
- **Machine limits:** the Mac runs Qwen in float32 (about 15 GB); anything longer than about 30 minutes
  runs in the background; real training only on DTU HPC (LSF, `bsub`).
- **Git:** work on a feature branch; merge into `main` only through a PR (README "Team rules").

---

## Why this file exists

`STATE.md`'s "Execution protocol" is the source of truth (keep them in sync). This file is the same
protocol shaped as a standalone pasteable prompt, and it front-loads task *selection*, which STATE.md
assumes you already know.
