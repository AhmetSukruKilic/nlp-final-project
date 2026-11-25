# Qwen LoRA 4 — Evaluation and write-up — PLAN

Part of the Qwen LoRA initiative, split per ADR-QL15. Goal, invariant, topology, data and training
contracts, decision table and out-of-scope list: `.ledgers/qwen-lora/PLAN.md`. Decisions:
`.ledgers/qwen-lora/DECISIONS.md` (one shared ADR-QL log; new ADRs go there).

## This ledger's slice

Score base and fine-tuned models with the unchanged Part V / V+1 / V+3 scripts, the outside benchmarks and the stage diagnostic, then write it up. Q10 and Q11 can start early; the rest needs trained adapters.

## Tasks

- Q10 — Adapter option in the evaluation scripts (depends on: Q02 (1-gate), Q07 (3-training))
- Q11 — Pick the outside benchmarks (depends on: —)
- Q12 — Evaluate every adapter, base vs fine-tuned tables (depends on: Q09 (3-training), Q10)
- Q13 — Run the outside benchmarks (depends on: Q09 (3-training), Q11)
- Q16 — Stage diagnostic on the adapters (depends on: Q10, Q12, Q15 (1-gate), C11 (crosslang-cosine))
- Q14 — Write-up: FINDINGS, results page, HANDOVER (depends on: Q12, Q13, Q16)
