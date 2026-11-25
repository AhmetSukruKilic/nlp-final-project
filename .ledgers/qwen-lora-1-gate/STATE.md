# Qwen LoRA 1 — Baseline and cosine gate — State

Last updated: 2026-11-25
Last session ended: **Q01 done (SPEC Part F written, out-of-scope lines amended).** Q02 code is on `main`;
its run on DTU HPC is pending (Uffe).

Prior: Ledger split from `.ledgers/qwen-lora/` (ADR-QL15), no task started. Tasks keep their Q-numbers.

## Execution protocol (follow exactly)

Read this file → read `.ledgers/qwen-lora/REFERENCE.md` once → read only the current task's file → check
"Blocked by other ledgers" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line, and the row in `.ledgers/qwen-lora/STATE.md` (umbrella index) → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q02 — Part V and V+3 on seven languages** (code done; HPC run pending, Uffe). Q01 is done. Q02 is first because Q15, the gate, needs its 7-language behaviour summary (and Kenji's crosslang C11 for the embeddings); the gate is what `.ledgers/qwen-lora-3-training/` Q09 waits for. Trap: Q02 rewrites the shared `vlm_qwen25_vl_3b.npz`; no other ledger's Qwen job may run at the same time.

## Blocked by other ledgers

- **Q15 ← C11 (`.ledgers/crosslang-cosine/`, Kenji)** — the shared Qwen embedding extraction
  (`src/qwen_states.py` + `qwen_states_qwen25_vl_3b.npz`, ADR-QL16). Start Q15 only when C11 is `done` and
  merged to `main`; take the npz from the team drive (check the sha256 in `qwen_states_meta.json`) or
  regenerate it with `.venv/bin/python -m scripts.run_qwen_states`.

This ledger blocks others:
- Q15 → `.ledgers/qwen-lora-3-training/` Q09 (gate verdicts in `vlm_gate.csv` and Q15's Notes).
- Q02 → `.ledgers/qwen-lora-4-eval/` Q10 (Q10 edits the same scripts after Q02).
- Q15 → `.ledgers/qwen-lora-4-eval/` Q16 (same scorer, adapters).
- Q01 should merge before any other ledger's write-up cites SPEC Part F.

## Shared files (do not run in parallel)

`SPEC.md` (Q01) is also edited by `.ledgers/qwen-lora-4-eval/` Q14, vlm-completion V01/V08, word-vectors W01/W10, zeroshot-layers Z02/Z07 — never at the same time. `scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/build_site.py`, `site/` (Q02) are also edited by 4-eval Q10/Q14 and other ledgers' write-ups.

## Open blockers / decisions for the user

See `.ledgers/qwen-lora/STATE.md` (umbrella) — owner blockers are kept in one place.

## Task ledger

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code or output this one needs; `(1-gate)` etc. names another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q01 | SPEC Part F and the out-of-scope change | | done | — |
| Q02 | Part V and V+3 on seven languages, base baselines | | in_progress | — |
| Q15 | Stage diagnostic on the base model (cosine gate) | | todo | Q02, C11 (crosslang-cosine) |

## Critical path

Q02 + crosslang C11 → Q15 → (gate) → 3-training Q09.
