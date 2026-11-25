# Z09 — C write-up: FINDINGS section and results-page table
REPO: this · Depends: Z08 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" → "Done when: the table exists
for four label languages and the per-class F1 list is saved for error analysis", and "Order and split"
step 3 (table in `FINDINGS.md`, one section on the results page).

Write C up: one `FINDINGS.md` section and one results-page section with the zero-shot table. Uses the same
site files as Z03, so not in parallel with it.

## Before / After

| | Today | After this task |
|---|---|---|
| A reader of `site/index.html` | no zero-shot result | a "Classifying photos from a written label" section: table of top-1, top-5, MRR, macro F1, mAP, P@10 per model x label language x class set, with chance and coverage |
| A reader of `FINDINGS.md` | — | a numbered section with the same table (photo → label and label → photo), coverage per language, the CLIP text baseline row, and the 5 worst classes for DINOv3-H in English with their top confusion |
| No `zeroshot.csv` (fresh clone) | — | the site builds as before; the section stays hidden |

**Unchanged on purpose:** every existing site section and data key, including Z03's `d2_layers`; every
existing `FINDINGS.md` section and number.

## Non-negotiables
- Every number traces to `zeroshot.csv`, `zeroshot_per_class.csv` or `zeroshot_labels.csv`
  (`verify-findings`).
- Compare languages only on the same class set (`covered_<l>` rows for both English and `l`); state n,
  coverage and chance for each.
- Say that the `clip_b16` rendered rows and the `clip_text` rows use different features (ADR-ZL07).
- Mention that labels are MUSE first targets and some are wrong senses (ADR-ZL06). No photo on the page.

## Context (anchors)
- `results/<user>/core/zeroshot.csv` (columns in PLAN.md "Data and output contract"),
  `zeroshot_per_class.csv`, `zeroshot_labels.csv`.
- `scripts/build_site.py` — `vlm()` :44–60 pattern; Z03's `d2_layers()`; `main` :63–75.
- `site/template.html` — section pattern `vlmPanel` :202; Z03's `layersPanel`; table helpers used by the
  "Every concept" section :190 and `drawTable` :338.
- `FINDINGS.md` — use the next free section number; "Reproduce" :400.
- Conflicts: qwen-lora Q02 (conditional), Q14; word-vectors write-up tasks; Z03.

## Files touched
- `scripts/build_site.py` — edit (`zeroshot()` → `data["zeroshot"]`)
- `site/template.html` — edit (one hidden section `zeroshotPanel`)
- `site/index.html` — regenerated
- `FINDINGS.md` — edit (new numbered section; "Reproduce" lines for `build_zeroshot_photos`,
  `build_zeroshot_labels`, `run_zeroshot`)

## Steps
- [ ] `zeroshot()` in `build_site.py`: read the CSVs if present, return rows (rounded to 3) and coverage;
      `None` otherwise.
- [ ] Template: section with a direction toggle (photo → label / label → photo) and a class-set picker
      (`all`, `covered_es`, `covered_fr`, `covered_ru`); a table model x label language; chance and
      coverage under it.
- [ ] `.venv/bin/python -m scripts.build_site`; check the section's data in `site/index.html`.
- [ ] `FINDINGS.md`: section "Classifying photos from a written label (SPEC C)" with the tables,
      coverage, CLIP text baseline, 5 worst classes, limits (MUSE first target, 20 photos per class,
      centering set of ADR-ZL04 or its successor).
- [ ] Run `verify-findings`, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- Results page shows the C section; `FINDINGS.md` has the section; every number matches the CSVs.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site \
  && grep -c '"zeroshot":{' site/index.html && grep -n 'id="zeroshotPanel"' site/template.html \
  && grep -n "SPEC C)" FINDINGS.md && grep -n "scripts.run_zeroshot" FINDINGS.md
```

Expected: tests pass, `site/index.html (… KB)`, `1`, one template hit, FINDINGS hits for each.

## Notes
