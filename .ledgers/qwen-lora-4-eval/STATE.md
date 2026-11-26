# Qwen LoRA 4 — Evaluation and write-up — State

Last updated: 2026-11-25
Last session ended: **Q10 code and tests done on `claude/q10-adapter-option` (real-model checks left for DTU HPC); Q13 setup notes written.**

Prior: Q11 done: ADR-QL18 picks MTVQA and MMStar (VLMEvalKit).

Prior: Ledger split from `.ledgers/qwen-lora/` (ADR-QL15), no task started. Tasks keep
their Q-numbers. Shared plan, decisions (ADR-QL log) and reference stay in `.ledgers/qwen-lora/`.

## Execution protocol (follow exactly)

Read this file → read `.ledgers/qwen-lora/REFERENCE.md` once → read only the current task's file → check
"Blocked by other ledgers" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line, and the row in `.ledgers/qwen-lora/STATE.md` (umbrella index) → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q10 — Adapter option in the evaluation scripts** (waits for 1-gate Q02 run and 3-training Q07). Q11 is done (ADR-QL18: MTVQA + MMStar). Q13 reads ADR-QL18 and its open items before the first benchmark run.

## Blocked by other ledgers

- Q10 waits for `.ledgers/qwen-lora-1-gate/` Q02 and `.ledgers/qwen-lora-3-training/` Q07.
- Q12, Q13 wait for `.ledgers/qwen-lora-3-training/` Q09 (adapters).
- Q16 waits for `.ledgers/qwen-lora-1-gate/` Q15 and `.ledgers/crosslang-cosine/` C11 (Kenji's shared
  `src/qwen_states.py`, ADR-QL16).
- If the gate allows no run, Q12, Q13, Q16 are retired and Q14 writes up the gate result instead (new ADR first).

## Shared files (do not run in parallel)

`scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/run_conflict.py`, `src/vlm.py` (Q10) — after 1-gate Q02, and vlm-completion V05 reads `VLM` internals. `SPEC.md`, `FINDINGS.md`, `HANDOVER.md`, `README.md`, `scripts/build_site.py`, `site/` (Q14) — also edited by other ledgers' write-ups; never at the same time.

## Open blockers / decisions for the user

See `.ledgers/qwen-lora/STATE.md` (umbrella) — owner blockers are kept in one place.

## Task ledger

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code or output this one needs; `(1-gate)` etc. names another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q10 | Adapter option in the evaluation scripts | | in_progress (code + tests on `claude/q10-adapter-option`; HPC checks pending) | Q02 (1-gate), Q07 (3-training) |
| Q11 | Pick the outside benchmarks | | done | — |
| Q12 | Evaluate every adapter, base vs fine-tuned tables | | todo | Q09 (3-training), Q10 |
| Q13 | Run the outside benchmarks | | todo | Q09 (3-training), Q11 |
| Q16 | Stage diagnostic on the adapters | | todo | Q10, Q12, Q15 (1-gate), C11 (crosslang-cosine) |
| Q14 | Write-up: FINDINGS, results page, HANDOVER | | todo | Q12, Q13, Q16 |

## Critical path

(3-training Q09) → Q12 → Q16 → Q14.
