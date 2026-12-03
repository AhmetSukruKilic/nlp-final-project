# Q11 — Pick the outside benchmarks
REPO: this · Depends: — · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

Our own tests use 50 rendered words; a fine-tune could overfit to that format. This research task picks
one public multilingual image–text benchmark and one English benchmark (forgetting check) that run on
Qwen2.5-VL-3B, and records the choice as a new ADR (requirement in ADR-QL09). Q13 runs them.

## Before / After

| | Today | After this task |
|---|---|---|
| "Which outside benchmark shows the gain?" | Unanswered | A new ADR titled `ADR-QL{NN} — {date} — Outside benchmarks` in `DECISIONS.md` (next free number; Q09 may have taken one first): two benchmarks, with languages covered, split and size, licence, download, evaluation tool and command, metric, expected base score for Qwen2.5-VL-3B if published, estimated GPU time |
| Q13's task file | Names "the Q11 benchmarks" | Unchanged; Q13 reads the "Outside benchmarks" ADR |

**Unchanged on purpose:** all code. This task writes only the ledger.

## Non-negotiables
- Verify every claim at its source (paper, dataset card, repo). No benchmark from memory alone; record the
  URL you checked for each fact.
- Requirements for the multilingual one: images + text in at least 3 of {es, ru, ar, fr, ja}, ideally
  including a trained language (es/ru/ar) and a held-out one (fr/ja); public; licence allows research use;
  evaluates in under ~4 GPU hours per model on one A100 (7 models: base + 6 adapters).
- English one: a standard VLM benchmark subset that Qwen2.5-VL reports or that a common evaluation tool
  (e.g. lmms-eval, VLMEvalKit) supports.
- Prefer a benchmark with an existing evaluation harness entry for Qwen2.5-VL, so Q13 writes no scorer.
- If nothing meets the multilingual requirement, say so in the ADR and propose the closest option.

## Context (anchors)
- `.ledgers/qwen-lora/DECISIONS.md` ADR-QL09 — the requirement.
- `.ledgers/qwen-lora/PLAN.md` — languages (ADR-QL02).
- `SPEC.md` Part V "Related work to check before citing" — same verification rule.

## Files touched
- `.ledgers/qwen-lora/DECISIONS.md` — edit (append the "Outside benchmarks" ADR)
- `.ledgers/qwen-lora-4-eval/tasks/Q11-pick-outside-benchmarks.md` — edit (Notes: candidates considered, with the
  reason each was kept or rejected)

## Steps
- [ ] List 4–6 candidates for the multilingual slot and 2–3 for English (search: multilingual VQA /
      captioning / visual reasoning benchmarks covering Spanish, Russian, Arabic, French, Japanese).
- [ ] For each: languages, size, licence, harness support, Qwen2.5-VL-3B published score; checked URLs.
- [ ] Pick one per slot by the requirements; append the ADR (context, decision, why not the others,
      consequences incl. GPU-hour estimate and the exact evaluation command).
- [ ] Fill `## Notes` with the candidate table.

## Definition of done
- The "Outside benchmarks" ADR exists and names both benchmarks with an evaluation command Q13 can run.

## Verification
`grep -n "^## ADR-QL[0-9]* — .* — Outside benchmarks" .ledgers/qwen-lora/DECISIONS.md && grep -c "http" .ledgers/qwen-lora-4-eval/tasks/Q11-pick-outside-benchmarks.md`

Expected: one ADR heading line; the URL count is at least the number of candidates listed.

## Notes
