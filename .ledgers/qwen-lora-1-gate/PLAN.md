# Qwen LoRA 1 — Baseline and cosine gate — PLAN

Part of the Qwen LoRA initiative, split per ADR-QL15. Goal, invariant, topology, data and training
contracts, decision table and out-of-scope list: `.ledgers/qwen-lora/PLAN.md`. Decisions:
`.ledgers/qwen-lora/DECISIONS.md` (one shared ADR-QL log; new ADRs go there).

## This ledger's slice

Write SPEC Part F, measure the base model on all seven languages, and run the stage-by-stage cosine diagnostic whose per-language verdict decides whether and how training happens (ADR-QL13, ADR-QL14). Runs first.

## Tasks

- Q01 — SPEC Part F and the out-of-scope change (depends on: —)
- Q02 — Part V and V+3 on seven languages, base baselines (depends on: —)
- Q15 — Stage diagnostic on the base model (cosine gate) (depends on: Q02, C11 in crosslang-cosine)
