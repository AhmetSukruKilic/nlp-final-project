# Qwen LoRA 3 — Training — State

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

**Q07 — LoRA training script**, once `.ledgers/qwen-lora-2-data/` Q06 is done. Until then this ledger waits. Trap: target LoRA modules by full path (the LM and ViT share module names).

## Blocked by other ledgers

- Q07 waits for `.ledgers/qwen-lora-2-data/` Q06 (dataset).
- Q09 waits for `.ledgers/qwen-lora-1-gate/` Q15 (gate verdicts).
- Q08/Q09: jobs are submitted by Uffe on his own DTU HPC access (ADR-QL17).
This ledger blocks:
- Q07 → `.ledgers/qwen-lora-4-eval/` Q10 (adapter format, `apply_adapter`).
- Q09 → `.ledgers/qwen-lora-4-eval/` Q12, Q13 (adapters).

## Shared files (do not run in parallel)

`.gitignore`, `requirements.txt` (Q07), `README.md`, `.gitignore` (Q08) — earlier edited by 2-data, later by 4-eval Q13/Q14; never concurrent. `hpc/eval.lsf` (Q08) is later edited by 4-eval Q13.

## Open blockers / decisions for the user

See `.ledgers/qwen-lora/STATE.md` (umbrella) — owner blockers are kept in one place.

## Task ledger

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code or output this one needs; `(1-gate)` etc. names another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q07 | LoRA training script and Mac smoke run | | in_progress (code and tests done; CUDA smoke running on DTU HPC) | Q06 (2-data) |
| Q08 | DTU HPC setup and smoke job | | todo | Q07 |
| Q09 | Learning-rate sweep and final runs (gated) | | todo | Q08, Q15 (1-gate) |

## Critical path

(2-data Q06) → Q07 → Q08 → Q09 (+ 1-gate Q15) → 4-eval Q12.
