# Qwen LoRA 2 — Training data — State

Last updated: 2026-11-25
Last session ended: **Ledger split from `.ledgers/qwen-lora/` (ADR-QL15), no task started.** Tasks keep
their Q-numbers. Shared plan, decisions (ADR-QL log) and reference stay in `.ledgers/qwen-lora/`.

## Execution protocol (follow exactly)

Read this file → read `.ledgers/qwen-lora/REFERENCE.md` once → read only the current task's file → check
"Blocked by other ledgers" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line, and the row in `.ledgers/qwen-lora/STATE.md` (umbrella index) → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q03 — Leakage-proof class split** (Q04 can run in parallel). Both have no dependencies; Q05 needs both. Trap: Q04's live call needs Uffe's key in `.env` (never printed or committed); port from `reference/satir-llm/`.

## Blocked by other ledgers

Nothing in code. Gateway access and key: Uffe's own (ADR-QL17); the client source to port is in `reference/satir-llm/`; endpoint examples (curl, Python, models, prices) in `reference/llm-gateway.md`. People blocker: native spot check of `spot_check.tsv` after Q05 (blocks 3-training Q09's final seeds). This ledger blocks:
- Q06 → `.ledgers/qwen-lora-3-training/` Q07 (training reads the dataset).

## Shared files (do not run in parallel)

`.gitignore` (Q04, Q06), `requirements.txt` (Q04), `README.md` (Q04), `scripts/setup.sh` (Q06) are also edited by 3-training Q07/Q08 and 4-eval Q13/Q14 — those run later, so no clash inside the Qwen ledgers; word-vectors W02 also edits `requirements.txt` — not at the same time as Q04.

## Open blockers / decisions for the user

See `.ledgers/qwen-lora/STATE.md` (umbrella) — owner blockers are kept in one place.

## Task ledger

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code or output this one needs; `(1-gate)` etc. names another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q03 | Leakage-proof class split | | in_progress (code done; run on Mac pending, Uffe) | — |
| Q04 | Port the SatIR LLM client | | todo | — |
| Q05 | Training names in es, ru, ar | | todo | Q03, Q04 |
| Q06 | Dataset builder | | todo | Q03, Q05 |

## Critical path

Q03 + Q04 → Q05 → Q06 → 3-training Q07.
