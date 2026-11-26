# Qwen LoRA fine-tune — State (umbrella index)

Last updated: 2026-11-25
Last session ended: **Cloud session: Q01 and Q11 done; Q03 and Q04 code done, waiting on Uffe's Mac.**
Q03: run `scripts.build_ft_split` against the parquet (Hugging Face blocked in the cloud). Q04: live smoke
with `NLP_LLM_API_KEY` in `.env`. Q02 run on DTU HPC still pending. 83 tests pass (5 font tests skip
without `data/fonts/`).

Prior: **Ledger split into four ordered ledgers (ADR-QL15); cosine gate added (ADR-QL14).**
No task started. Task IDs are unchanged; task files moved into the sub-ledgers below. This folder keeps the
shared PLAN, DECISIONS (one ADR-QL log), REFERENCE and the split-run plan. Starting point: `main` with
Part V, V+1, V+3, V+4, Uffe's nearest-photo figures and diffusion decode, and the owner's PR #6/#7
(ImageNet contact sheets and generated images committed, `verify-data-hygiene` skill removed). 51 tests
pass with `.venv/bin/python -m pytest -q tests`.

Prior: **Ledger written, no task started** (single ledger Q01–Q16, before the split).

## How to work this initiative

1. Pick a sub-ledger from the table below whose next task is unblocked.
2. Paste that sub-ledger's `EXECUTION_PROMPT.md` into a fresh session. One session = one task.
3. The session updates the sub-ledger's STATE.md **and** the task's row here.

Parallel option: `split-run/run-ledger.md` runs the tasks as four agent lanes with one controller.

## Order

```
1-gate      Q01 ┐
            Q02 ─┴─ Q15 ══ GATE ══╗                 Q15 also waits for Kenji's crosslang C11 (embeddings)                 (verdict per language: train-A / train-B / rethink / drop / none)
2-data      Q03 ┐                 ║
            Q04 ┴─ Q05 ─ Q06 ─┐   ║
3-training                    Q07 ─ Q08 ─ Q09 ◄═════╝ (only the runs the gate allows)
4-eval      Q11 ──────────────────────────┐
            Q10 ◄─ Q02, Q07               │
                       Q12 ◄─ Q09, Q10    Q13 ◄─ Q09, Q11
                       Q16 ◄─ Q10, Q12, Q15
                       Q14 ◄─ Q12, Q13, Q16
```

1-gate and 2-data start at once. 3-training starts when 2-data's Q06 is done; its Q09 also waits for the
gate. 4-eval's Q11 can start any time; Q10 after Q02 and Q07; the rest after Q09.

## Sub-ledgers

| # | Ledger | Tasks | Blocked by | Blocks |
|---|---|---|---|---|
| 1 | `.ledgers/qwen-lora-1-gate/` | Q01, Q02, Q15 | crosslang-cosine C11 (Q15) | 3-training Q09 (gate), 4-eval Q10 (Q02), Q16 (Q15) |
| 2 | `.ledgers/qwen-lora-2-data/` | Q03, Q04, Q05, Q06 | — | 3-training Q07 (Q06) |
| 3 | `.ledgers/qwen-lora-3-training/` | Q07, Q08, Q09 | 2-data Q06; 1-gate Q15 | 4-eval Q10 (Q07), Q12, Q13 (Q09) |
| 4 | `.ledgers/qwen-lora-4-eval/` | Q10, Q11, Q12, Q13, Q16, Q14 | 1-gate Q02, Q15; 3-training Q07, Q09; crosslang-cosine C11 (Q16) | — |

## All tasks (status mirror — each sub-ledger's STATE.md is the source of truth)

| ID | Title | Ledger | Status | Depends on |
|----|-------|--------|--------|------------|
| Q01 | SPEC Part F and the out-of-scope change | 1-gate | done | — |
| Q02 | Part V and V+3 on seven languages, base baselines | 1-gate | in_progress (HPC setup done; GPU job queued 2026-11-25, see 1-gate STATE "Q02 run status") | — |
| Q15 | Stage diagnostic on the base model (cosine gate) | 1-gate | done | Q02, C11 (crosslang-cosine) |
| Q03 | Leakage-proof class split | 2-data | done | — |
| Q04 | Port the SatIR LLM client | 2-data | blocked (live smoke only, Uffe's key) | — |
| Q05 | Training names in es, ru, ar | 2-data | blocked (code and tests done; run needs a gateway key that works: HTTP 401) | Q03, Q04 |
| Q06 | Dataset builder | 2-data | in_progress (code, tests and smoke build done; real build waits for Q05 names.tsv) | Q03, Q05 |
| Q07 | LoRA training script and Mac smoke run | 3-training | done | Q06 |
| Q08 | DTU HPC setup and smoke job | 3-training | done | Q07 |
| Q09 | Learning-rate sweep and final runs (gated) | 3-training | todo | Q08, Q15 |
| Q10 | Adapter option in the evaluation scripts | 4-eval | in_progress (code + tests done; HPC checks pending) | Q02, Q07 |
| Q11 | Pick the outside benchmarks | 4-eval | done | — |
| Q12 | Evaluate every adapter, base vs fine-tuned tables | 4-eval | todo | Q09, Q10 |
| Q13 | Run the outside benchmarks | 4-eval | todo | Q09, Q11 |
| Q16 | Stage diagnostic on the adapters | 4-eval | todo | Q10, Q12, Q15, C11 (crosslang-cosine) |
| Q14 | Write-up: FINDINGS, results page, HANDOVER | 4-eval | todo | Q12, Q13, Q16 |

## Critical path

Q02 + crosslang C11 (Kenji) → Q15 (gate) and Q03 + Q04 → Q05 → Q06 → Q07 → Q08 → Q09 → Q12 → Q16 → Q14.

## Environment

- Mac: `.venv/` exists with torch, transformers 5.23; `bash scripts/setup.sh` recreates it. Qwen weights
  are in the Hugging Face cache. ImageNet val parquet in `.downloads/imagenet_val/`.
- LLM gateway: Uffe puts his own `NLP_LLM_API_KEY=...` in `.env` (gitignored by Q04). Never print it.
- DTU HPC: Uffe's own access; Q08 sets it up (DTU's documented login nodes are `login1.hpc.dtu.dk` /
  `login2.hpc.dtu.dk`).

## Open blockers / decisions for the user

- **Gateway key (Uffe):** Q04's live smoke and Q05's run need a course-gateway key that works; the key
  in the HPC `.env` gets HTTP 401 (2026-11-26). Q05 → Q06 → Q09 wait on it. (Q03 done on DTU HPC.)
- The native-speaker spot check was dropped 2026-11-26 (ADR-QL19).

Resolved 2026-11-25 (ADR-QL17): Uffe has his own access to the course LLM gateway (key in his `.env`) and
to DTU HPC; the SatIR client source is in `.ledgers/qwen-lora-2-data/reference/satir-llm/`.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Run C: LoRA on LM layers 28–36 only** — where the routes meet in Part V. Trigger: Q12 shows run A
  beats run B clearly.
- **Qwen2.5-VL-7B** — trigger: 3B gains are within the confidence intervals of base.
- **V+1 conflict test on es, ru, ar** — needs non-word rules for Arabic. Trigger: Q12 shows the fine-tune
  changes the English/Mandarin conflict shares.
- **Train on more photos (ImageNet train split)** — trigger: dev metric still rising at the end of 2 epochs.
