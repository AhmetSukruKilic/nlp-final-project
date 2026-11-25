# Qwen LoRA fine-tune — Execution Prompt (umbrella)

This initiative is split into four ledgers (ADR-QL15). Do not run tasks from this folder. Pick the
sub-ledger whose next task is unblocked (see `.ledgers/qwen-lora/STATE.md`) and paste **its** prompt:

- `.ledgers/qwen-lora-1-gate/EXECUTION_PROMPT.md` — Q01, Q02, Q15 (SPEC, baselines, cosine gate)
- `.ledgers/qwen-lora-2-data/EXECUTION_PROMPT.md` — Q03, Q04, Q05, Q06 (split, LLM client, names, dataset)
- `.ledgers/qwen-lora-3-training/EXECUTION_PROMPT.md` — Q07, Q08, Q09 (script, HPC, gated runs)
- `.ledgers/qwen-lora-4-eval/EXECUTION_PROMPT.md` — Q10, Q11, Q12, Q13, Q16, Q14 (evaluation, write-up)

Shared by all four: `PLAN.md`, `DECISIONS.md` (append new ADR-QL entries here), `REFERENCE.md`, and the
umbrella `STATE.md` (one status mirror row per task, kept in step by every session).
