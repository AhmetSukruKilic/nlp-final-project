# Qwen LoRA 2 — Training data — PLAN

Part of the Qwen LoRA initiative, split per ADR-QL15. Goal, invariant, topology, data and training
contracts, decision table and out-of-scope list: `.ledgers/qwen-lora/PLAN.md`. Decisions:
`.ledgers/qwen-lora/DECISIONS.md` (one shared ADR-QL log; new ADRs go there).

## This ledger's slice

Build everything training needs: the leakage-proof class split, the ported LLM client, training names in es/ru/ar, and the dataset. Not gated by the cosine check: the same data serves every verdict. Runs in parallel with 1-gate.

## Tasks

- Q03 — Leakage-proof class split (depends on: —)
- Q04 — Port the SatIR LLM client (depends on: —)
- Q05 — Training names in es, ru, ar (depends on: Q03, Q04)
- Q06 — Dataset builder (depends on: Q03, Q05)
