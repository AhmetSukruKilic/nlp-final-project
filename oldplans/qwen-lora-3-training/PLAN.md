# Qwen LoRA 3 — Training — PLAN

Part of the Qwen LoRA initiative, split per ADR-QL15. Goal, invariant, topology, data and training
contracts, decision table and out-of-scope list: `.ledgers/qwen-lora/PLAN.md`. Decisions:
`.ledgers/qwen-lora/DECISIONS.md` (one shared ADR-QL log; new ADRs go there).

## This ledger's slice

Write the LoRA training loop, set up DTU HPC, and train only the runs the cosine gate allows (ADR-QL14): run A (LM) and/or run B (vision), learning-rate sweep then 3 seeds.

## Tasks

- Q07 — LoRA training script and Mac smoke run (depends on: Q06 (2-data))
- Q08 — DTU HPC setup and smoke job (depends on: Q07)
- Q09 — Learning-rate sweep and final runs (gated) (depends on: Q08, Q15 (1-gate))
