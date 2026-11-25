# Qwen LoRA fine-tune — State

Last updated: 2026-11-25
Last session ended: **Ledger written, no task started.** Planning session with the owner fixed every
decision in `DECISIONS.md` (ADR-QL01 to ADR-QL12). Copies of the owner's `plan-initiative` and
`update-initiative` skills were added to `.claude/skills/`. Starting point: `main` at `fb6a753` (Part V,
V+1, V+3, V+4, Uffe's nearest-photo figures and diffusion decode merged), 51 tests pass with
`.venv/bin/python -m pytest -q tests`. Part V base numbers for es/ru/zh/en are in
`results/ahmetsukrukilic/core/vlm_layers.csv` and `vlm_behaviour_summary.csv`; fr, ar, ja do not exist
yet (Q02).

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q01 — SPEC Part F and the out-of-scope change** (this repo).
First because every later task cites SPEC Part F, and the project rule is that a method is written into
`SPEC.md` before any result exists. It depends on nothing. The trap: copy the fixed numbers (LoRA rank,
learning rates, seeds, example counts) from `PLAN.md` exactly; do not invent new ones. Q02, Q03, Q04 and
Q11 can run in parallel with it.

Parallel option: `split-run/run-ledger.md` runs this ledger as 4 agent lanes (A: Q04→Q09, B: Q03,
C: Q02→Q15→Q10, D: Q01→Q11, then Q12 ∥ Q13, then Q16, then Q14) with one controller session. Serial execution with
`EXECUTION_PROMPT.md` stays valid; pick one mode per run.

## Environment

- Mac: `.venv/` exists with torch, transformers 5.23; `bash scripts/setup.sh` recreates it. Qwen weights
  are in the Hugging Face cache. ImageNet val parquet in `.downloads/imagenet_val/`.
- LLM gateway: the owner puts `NLP_LLM_API_KEY=...` in `.env` (gitignored by Q04). Never print it.
- DTU HPC: owner's student account; Q08 sets it up. SSH host to confirm with the owner
  (DTU's documented login nodes are `login1.hpc.dtu.dk` / `login2.hpc.dtu.dk`).

## Open blockers / decisions for the user

- **Is the `st4011.loping151.net` gateway allowed for the NLP course project?** The subdomain suggests a
  different course. Unblocks Q04's live smoke call and Q05's LLM translations. If not allowed, append an
  ADR choosing another translator.
- **Set `NLP_LLM_API_KEY` in this repo's `.env`** (same value as `SATIR_LLM_API_KEY` in SatIR's `.env`,
  copied by the owner, not by an agent). Unblocks Q04 live smoke, Q05.
- **Native-speaker spot check** of `data/finetune/spot_check.tsv` (30 rows each: es, ru, ar) after Q05.
  Unblocks Q09's final runs (the sweep may start before).
- **DTU HPC access**: SSH host, which GPU queues the student account may use. Unblocks Q08.

## Task ledger (Q01–Q16)

Statuses: todo → in_progress → done → (blocked if waiting on user).
`Repo`: blank = this repo.
`Depends on`: only tasks whose code this one needs — not "comes after".

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q01 | SPEC Part F and the out-of-scope change | | todo | — |
| Q02 | Part V and V+3 on seven languages, base baselines | | todo | — |
| Q03 | Leakage-proof class split | | todo | — |
| Q04 | Port the SatIR LLM client | | todo | — |
| Q05 | Training names in es, ru, ar | | todo | Q03, Q04 |
| Q06 | Dataset builder | | todo | Q03, Q05 |
| Q07 | LoRA training script and Mac smoke run | | todo | Q06 |
| Q08 | DTU HPC setup and smoke job | | todo | Q07 |
| Q09 | Learning-rate sweep and final runs | | todo | Q08 |
| Q10 | Adapter option in the evaluation scripts | | todo | Q02, Q07 |
| Q11 | Pick the outside benchmarks | | todo | — |
| Q12 | Evaluate every adapter, base vs fine-tuned tables | | todo | Q09, Q10 |
| Q13 | Run the outside benchmarks | | todo | Q09, Q11 |
| Q14 | Write-up: FINDINGS, results page, HANDOVER | | todo | Q12, Q13, Q16 |
| Q15 | Stage diagnostic on the base model | | todo | Q02 |
| Q16 | Stage diagnostic on the six adapters | | todo | Q10, Q12, Q15 |

## Critical path

Q03 + Q04 → Q05 → Q06 → Q07 → Q08 → Q09 → Q12 → Q16 → Q14.

Q15 (added 2026-11-25, ADR-QL13) has no training dependency but must be committed before anyone reads a
Q09 result: its table is the written prediction for run A vs run B. It creates new files only, so it can
run in parallel with anything after Q02.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Run C: LoRA on LM layers 28–36 only** — where the routes meet in Part V. Trigger: Q12 shows run A
  beats run B clearly.
- **Qwen2.5-VL-7B** — trigger: 3B gains are within the confidence intervals of base.
- **V+1 conflict test on es, ru, ar** — needs non-word rules for Arabic. Trigger: Q12 shows the fine-tune
  changes the English/Mandarin conflict shares.
- **Train on more photos (ImageNet train split)** — trigger: dev metric still rising at the end of 2 epochs.
