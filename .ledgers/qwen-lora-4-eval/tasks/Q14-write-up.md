# Q14 — Write-up: FINDINGS, results page, HANDOVER
REPO: this · Depends: Q12, Q13, Q16 · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

The report needs the result in words a reader can check. This task writes the fine-tune section of
`FINDINGS.md`, adds a results-page section, and updates `HANDOVER.md`, `README.md` and the SPEC status,
with every number traced to `ft_compare.csv` or `ft_benchmarks.csv` (ADR-QL10).

## Before / After

| | Today | After this task |
|---|---|---|
| A reader of `FINDINGS.md` | Sections 1–10, nothing on fine-tuning | Section 11 "Fine-tuning the VLM (SPEC Part F)": setup, the comparison table, transfer, forgetting, LM vs vision, outside benchmarks, limits |
| The results page | Part I, V, V+ sections | + a fine-tune section from `ft_compare.csv` (base vs lm vs vision per language, intervals) |
| `HANDOVER.md` | Dated 2026-11-21, says V+ unbuilt | Current state: V+ built, Part F built, where adapters live, how to rerun |
| A null or negative result | — | Stated plainly, with the intervals that show it |

**Unchanged on purpose:** sections 1–10 of `FINDINGS.md` (except a one-line forward reference if needed),
all result CSVs.

## Non-negotiables
- Every number in the new text comes from a CSV row; run the `verify-findings` skill and fix every miss.
- A difference is called a gain only if its 95% interval excludes 0; otherwise "no clear change".
- State the limits: one model, 3 seeds, machine-translated training names (not checked by native speakers, ADR-QL19), 50 test
  concepts, rendered single words, outside benchmark caveats from the ADR.
- No marketing words. Same style as sections 7–10.

## Context (anchors)
- `FINDINGS.md` — sections `### 7.` :181 to `### 10.` :339, `## What this means` :366, `## What this does
  not show` :378, `## Next` :391, `## Reproduce` :400.
- `scripts/build_site.py` + `site/template.html` — one section per part; see how V+3 was added.
- `HANDOVER.md` — whole file is stale (2026-11-21).
- `README.md` — "Layout" list.
- `SPEC.md` — Part II status line, Part F (Q01).
- `results/<user>/core/ft_compare.csv`, `ft_compare.png`, `ft_benchmarks.csv`, `ft_runs.csv`, `ft_sweep.csv`,
  `vlm_stages.csv`, `vlm_stages.png` (Q15), `vlm_stages_compare.csv`, `vlm_stages_compare.png` (Q16).

## Files touched
- `FINDINGS.md` — edit (section 11, "What this means", "What this does not show", "Next", "Reproduce")
- `scripts/build_site.py` — edit
- `site/template.html` — edit
- `site/index.html` — regenerated
- `HANDOVER.md` — edit (rewrite the state sections)
- `README.md` — edit (layout lines for `src/llm`, `src/ft_*`, `hpc/`, `data/finetune/`)
- `SPEC.md` — edit (status line only: Part F built)

## Steps
- [ ] Draft section 11 from the two CSVs: table per language (base, lm, vision, difference with interval)
      for `pixels_photo_best` and `english_from_pixels`; prose for transfer (fr, ja), forgetting (en, zh,
      `photo_english`, English benchmark), reading check, LM vs vision, outside multilingual benchmark.
- [ ] Add the stage diagnostic (ADR-QL13): where each language loses its signal in the base model
      (`vlm_stages.csv`, Q15) and at which stage each run changed it (`vlm_stages_compare.csv`, Q16),
      checked against Q15's written prediction.
- [ ] Update "What this means", "What this does not show", "Next", "Reproduce" (training and eval commands).
- [ ] Add the results-page section; rebuild; open `site/index.html` and check it renders.
- [ ] Rewrite `HANDOVER.md` state; update `README.md` and the SPEC status line.
- [ ] Run `verify-findings`; fix every number it flags.

## Definition of done
- `verify-findings` passes for section 11 and the site section.
- `HANDOVER.md` describes the repo as it is.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site && grep -n "^### 11\. Fine-tuning the VLM" FINDINGS.md && grep -c "Fine-tuning the VLM" site/index.html && grep -n "Part F" HANDOVER.md
```

Expected: tests pass, site builds, the heading line, a non-zero count, at least one HANDOVER line. Then
the `verify-findings` skill reports no untraced number.

## Notes
