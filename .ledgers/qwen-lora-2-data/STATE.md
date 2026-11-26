# Qwen LoRA 2 — Training data — State

Last updated: 2026-11-25
Last session ended: **Q03 and Q04 code done in a cloud session; both wait on Uffe's Mac.** Q03 needs
the builder run against the ImageNet parquet (Hugging Face was blocked in the cloud); Q04 needs the live
smoke with his key in `.env`.

Prior: Ledger split from `.ledgers/qwen-lora/` (ADR-QL15), no task started. Tasks keep
their Q-numbers. Shared plan, decisions (ADR-QL log) and reference stay in `.ledgers/qwen-lora/`.

## Execution protocol (follow exactly)

Read this file → read `.ledgers/qwen-lora/REFERENCE.md` once → read only the current task's file → check
"Blocked by other ledgers" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line, and the row in `.ledgers/qwen-lora/STATE.md` (umbrella index) → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q03 — Leakage-proof class split**: run `scripts.build_ft_split` on the Mac (Verification block in the task file), then the Q04 live smoke. Q05 needs both. Trap: Q04's live call needs Uffe's key in `.env` (never printed or committed); port from `reference/satir-llm/`.

## Blocked by other ledgers

Nothing in code. Gateway access and key: Uffe's own (ADR-QL17); the client source to port is in `reference/satir-llm/`; endpoint examples (curl, Python, models, prices) in `reference/llm-gateway.md`. This ledger blocks:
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
| Q03 | Leakage-proof class split | | done | — |
| Q04 | Port the SatIR LLM client | | blocked (code and offline tests done; live smoke needs Uffe's key) | — |
| Q05 | Training names in es, ru, ar | | blocked (code and tests done; run needs a gateway key that works: HTTP 401) | Q03, Q04 |
| Q06 | Dataset builder | | in_progress (code, tests and smoke build done; real build waits for Q05 names.tsv) | Q03, Q05 |

## Critical path

Q03 + Q04 → Q05 → Q06 → 3-training Q07.
