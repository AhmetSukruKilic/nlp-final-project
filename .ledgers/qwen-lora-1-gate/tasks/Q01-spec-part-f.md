# Q01 — SPEC Part F and the out-of-scope change
REPO: this · Depends: — · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

The project rule is "fixed before seen": the method goes into `SPEC.md` before any result exists. This
task writes the fine-tune plan from `PLAN.md` and `DECISIONS.md` into `SPEC.md` as Part F and lifts the
"no training" ban for exactly this part. No code.

## Before / After

| | Today | After this task |
|---|---|---|
| A teammate reads `SPEC.md` "Out of scope" | "Training or fine-tuning any model" and "Fine-tuning or adapting the VLM" are forbidden | Both lines say training is out of scope except LoRA on Qwen2.5-VL-3B as fixed in Part F |
| A teammate looks for the fine-tune method | Not in SPEC | `## F. Fine-tuning the VLM (LoRA)` with languages, split, data, task, LoRA settings, sweep, seeds, evaluation, outputs, done criterion |
| The Part II status line and priority table | Do not mention F | Mention F as planned, for the report |

**Unchanged on purpose:** every existing Part I, Part II, V and V+ section's text, except the two
out-of-scope lines and the status/priority lines named above.

## Non-negotiables
- Copy numbers from `PLAN.md` "Training contract" and `DECISIONS.md` exactly (rank 16, alpha 32,
  dropout 0.05, lr {5e-5, 1e-4, 2e-4}, seeds 0/1/2, 8+8 examples per class per language, 50 dev classes,
  2 epochs, effective batch 16). Do not add new settings.
- Do not write any result or expectation as fact. Phrase predictions as questions.
- Keep the SPEC's style: plain sentences, "Output:" lines naming files and columns, "Done when:".

## Context (anchors)
- `SPEC.md`
  - Part II status line :97 ("Status (2026-11-21): V minimal version built ...").
  - Priority table :110-116.
  - `## V+. Extensions to V` :316 — place Part F after V+ and before `## Order and split` (:385).
  - `## Out of scope` :417; lines :419 ("Training or fine-tuning any model. The diffusion pictures stay an
    8-concept illustration.") and :423 ("Fine-tuning or adapting the VLM.").
- `.ledgers/qwen-lora/PLAN.md` — Goal, invariant, Data contract, Training contract.
- `.ledgers/qwen-lora/DECISIONS.md` — ADR-QL02 to ADR-QL10, ADR-QL13 (stage diagnostic), ADR-QL14 (gate).
- `FINDINGS.md` :181-366 — the Part V numbers that motivate F (cite, don't copy tables).

## Files touched
- `SPEC.md` — edit

## Steps
- [x] Add `## F. Fine-tuning the VLM (LoRA, added 2026-11-25, for the report)` after the V+ section with
      sub-points: question (meaning gap es/ru vs en/zh, with the four best-layer numbers from
      `results/ahmetsukrukilic/core/vlm_layers.csv`), languages (ADR-QL02), split (ADR-QL05), data
      (ADR-QL06), task and prompts (ADR-QL03, quote the two questions verbatim), LoRA runs A and B with
      module lists (ADR-QL04), training settings and sweep, evaluation (ADR-QL08: Part V and V+3 on 7
      languages, V+1 en/zh, `--adapter/--tag`), outside benchmarks (ADR-QL09, "chosen in Q11 before
      training ends"), outputs (`ft_sweep.csv`, `ft_runs.csv`, `ft_compare.csv`, `ft_compare.png`,
      `ft_benchmarks.csv`), compute (DTU HPC, LSF), risks (machine translations; one model; 3 seeds),
      "Done when:" (ADR-QL10).
- [x] Add to Part F the stage diagnostic (ADR-QL13: stages S0–S4, pairs, rank-1 + cosine columns) and the
      gate table of ADR-QL14 verbatim, stated as fixed before Q15 runs.
- [x] Edit :419 to "Training or fine-tuning any model, except the LoRA fine-tune of Part F. The diffusion
      pictures stay an 8-concept illustration."
- [x] Edit :423 to "Fine-tuning the VLM beyond Part F (no full fine-tuning, no other VLM)."
- [x] Update the Part II status line and add a priority-table row for F ("report").
- [x] Re-read Part F against `PLAN.md` line by line; every number must match.

## Definition of done
- `SPEC.md` has a Part F that a teammate could implement from without the ledger.
- The out-of-scope section no longer forbids Part F, and still forbids everything else it did.
- No other SPEC section changed.

## Verification
`grep -n "^## F\. Fine-tuning the VLM" SPEC.md && grep -n "except the LoRA fine-tune of Part F" SPEC.md && ! grep -n "^- Training or fine-tuning any model\. The diffusion" SPEC.md && git diff --stat main -- SPEC.md && .venv/bin/python -m pytest -q tests`

Expected: the two greps print one line each, the negative grep prints nothing, the diff touches only
`SPEC.md`, tests pass. Then read `git diff main -- SPEC.md` and confirm no line outside Part F, the status
line, the priority table and the two out-of-scope lines changed.

## Notes
2026-11-25 (cloud session, no GPU):
- `SPEC.md` Part F inserted after V+ and before "Order and split" (lines 387 to 485). It covers question,
  model and code, languages, split, data, task with both questions verbatim, LoRA runs A and B, settings
  and sweep, the stage diagnostic (ADR-QL13 with the ADR-QL14 cosine columns), the gate table copied
  from ADR-QL14, evaluation, outside benchmarks, compute, outputs, risks, "Done when:".
- Best-layer numbers read from `results/ahmetsukrukilic/core/vlm_layers.csv` (`pixels_photo`, readout
  `last`, earliest layer on a tie): en 0.90 (layer 34), zh 0.84 (35), ru 0.50 (36), es 0.48 (36). They
  match PLAN.md and FINDINGS.md.
- Out-of-scope lines edited as the task says. Status line got one added sentence; priority table got row 6
  (F, report).
- Every number checked against PLAN.md "Training contract" and DECISIONS.md: rank 16, alpha 32, dropout
  0.05, lr {5e-5, 1e-4, 2e-4}, seeds 0/1/2, 8+8 per class per language, 48 per class, 50 dev classes,
  2 epochs, effective batch 16, 3% warm-up, cosine schedule. No new settings.
- Verification: both greps print one line, the negative grep prints nothing, `git diff --stat main --
  SPEC.md` shows only SPEC.md (100 insertions, 3 deletions), tests 46 passed, 5 skipped (the 5 skips are
  render tests that need `data/fonts/`, which is not in the cloud checkout).
