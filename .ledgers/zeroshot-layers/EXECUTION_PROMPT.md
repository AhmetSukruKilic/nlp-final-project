# Zero-shot classification and layer-by-layer reading — Execution Prompt

Paste this verbatim as the prompt for each new session working the `.ledgers/zeroshot-layers/` ledger. One
session = one task. The session has no memory of prior sessions — everything needed lives in these files.

---

## Prompt (copy from here down)

You are executing one task from the Zero-shot classification and layer-by-layer reading ledger in
`.ledgers/zeroshot-layers/`. Follow this protocol exactly, in order. Do not skip steps, do not batch
multiple tasks, do not improvise scope beyond the task file.

1. **Read `.ledgers/zeroshot-layers/STATE.md` in full** — ledger, statuses, the "Current task" pointer and
   the cross-ledger file conflicts.
2. **Pick the task:**
   - If "Current task" names one, use it — unless the user's message this session names a different ID,
     in which case the user wins.
   - Otherwise take the first `todo` row whose `Depends on` is empty or all-`done` (an `ext:` dependency
     counts as done only when that ledger's STATE.md says so). Ties go to the earlier row.
   - If a task in another ledger that shares a file with yours (STATE.md "Cross-ledger file conflicts") is
     `in_progress`, pick another eligible task or stop and report.
   - If nothing is eligible, stop and report — don't invent work.
3. **Name the terminal** the moment the task is picked: `{ID} — <3–5 word description>` (e.g.
   `Z02 — D2 per-block run`). The Bash tool has no `/dev/tty`, so write the title to the parent `claude`
   process's tty:
   ```bash
   p=$$; while t=$(ps -o tty= -p $p | tr -d ' '); [ -z "$t" ] || [ "$t" = "??" ]; do p=$(ps -o ppid= -p $p | tr -d ' '); done
   printf '\033]0;%s\007' "Z02 — D2 per-block run" > "/dev/$t"
   ```
   Then always ask the user to run `/rename {ID} — <description>` too, and go on. A clean exit proves
   nothing: the `printf` succeeds even when the title renders nowhere — an editor terminal that ignores
   OSC titles, or a session running in an IDE panel with no terminal tab. Never report the terminal named.
4. **Read `.ledgers/zeroshot-layers/REFERENCE.md` once.** Trust it; patch it only if stale.
5. **Read only the current task's file** in `.ledgers/zeroshot-layers/tasks/`. Other task files belong to
   other sessions.
6. **Do the work.** Tick each `## Steps` checkbox as you go. Stay in scope — note adjacent work in the
   STATE.md Backlog, don't fold it in.
7. **Run the `## Verification` command exactly as written.** Don't claim done without seeing it pass. If it
   fails, fix the code — never the command.
8. **Mark it done:** fill the task file's `## Notes`; flip the STATE.md ledger row to `done`; repoint
   "Current task"; rewrite "Last session ended" (keep the old one as `Prior: …`).
9. **Commit** as `Z{NN}: <title>`, including the `.ledgers/zeroshot-layers/` file changes. No AI
   attribution lines (no `Co-Authored-By`, no "Generated with" footer, no session links).
10. **STOP.** The next task is the next session's job.

### If a controller dispatched this task as a parallel lane

Do steps 4–8's task-file parts only: tick steps, fill `## Notes`, run the verification, commit on your
lane branch. Skip naming the terminal (step 3), the STATE.md edits and any push — the controller does them
when it merges your work.

### If blocked mid-task

Set the row to `blocked`, write the blocker into STATE.md's "Open blockers" section (what's needed, which
tasks it unblocks), and stop. Don't guess at the word-vectors E0 contract or at an owner decision on a
proposed ADR.

### Guardrails that apply regardless of task

- **Never write to the agent's local memory** (`~/.claude/projects/*/memory/`, `MEMORY.md`) — no creating,
  editing or deleting a memory file. **Hard rule.** If something seems worth remembering, say so to the
  user and write it only after they approve. What the next session needs goes in the ledger, not in memory.
- **Invariant as a stop condition:** if anything you are about to do would change
  `data/photos/manifest.json`, `N_CONCEPTS`, `SAMPLE_SEED`, `data/paper_class_names.tsv`, or what any
  existing caller of `src/embed.py` gets back, stop and tell the user.
- **Data hygiene:** any figure that shows photos goes to `results/*/core/nearest/`. Never commit `*.npz`,
  weights, `.venv`, caches or `.env`; never read or print `.env`. Before every commit, check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged). The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7).
- **Fixed before seen:** a method detail not in `SPEC.md` Part II C/D2 or `DECISIONS.md` is decided with an
  appended ADR before the run that uses it, never after looking at results. A **proposed** ADR is not
  usable until the owner confirms it (STATE.md "Open blockers").
- **Other ledgers' files:** do not edit `src/vocab.py` (word-vectors E0), `src/vlm.py`,
  `scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/run_conflict.py`, `.gitignore`,
  `requirements.txt`, `scripts/setup.sh`, `README.md` (qwen-lora).
- **Machine limits:** model runs longer than a few minutes go in the background; unit tests never download.
- **Git:** work on a feature branch; merge into `main` only through a PR (README "Team rules").

---

## Why this file exists

`STATE.md`'s "Execution protocol" is the source of truth (keep them in sync). This file is the same
protocol shaped as a standalone pasteable prompt, and it front-loads task *selection*, which STATE.md
assumes you already know.
