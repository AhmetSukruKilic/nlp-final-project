# Z03 — D2 write-up: FINDINGS section and results-page plot
REPO: this · Depends: Z02 · Status: done (FINDINGS only, ADR-ZL09)
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "D. Why it works" → D2, "Done when: … the layer plot is on the results
page", and "Order and split" step 3 ("Each part adds its table to `FINDINGS.md` and one section to the
results page").

Z02 produced `layers.csv`. This task writes the result up: one `FINDINGS.md` section and one results-page
section with per-block curves. Z09 does the same for C later (same files, so not in parallel).

## Before / After

| | Today | After this task |
|---|---|---|
| A reader of `site/index.html` | sees Part I and Part V only | sees a "Where in the network" section: per model, rank-1 share against block, word → photos and word → English word, chance line |
| A reader of `FINDINGS.md` | no per-block result for Part I models | a numbered section: table of the block where each language first beats chance and the last-block value, with intervals, n = 50, chance 0.02 |
| No `layers.csv` (fresh clone without Z02 outputs) | — | the site builds as before; the section stays hidden |

**Unchanged on purpose:** every existing site section and its data keys (`vlm`, `generated`, `seeds`,
Part I keys), every existing `FINDINGS.md` section and number.

## Non-negotiables
- Every number traces to `layers.csv` or `metrics.csv` (run `verify-findings`).
- Claims about meaning use `<lang>_photo`; `<lang>_en` is described as the spelling score.
- "A is higher than B" only where 95% intervals do not overlap; otherwise "cannot be told apart".
- No photos on the page.

## Context (anchors)
- `results/<user>/core/layers.csv` (Z02), columns `model, block, pair, top1, lang, against, n, ci_low,
  ci_high, median_rank`.
- `scripts/build_site.py` — `vlm()` :44–60 is the pattern (CSV → nested dict, `None` when the file is
  missing); `main` :63–75 adds `data["vlm"] = vlm()`.
- `site/template.html` — `vlmPanel` section :202 (hidden until data), `lineChart(title, series, y, ticks,
  dashed)` :398, `drawVlm` :417 (how a section unhides and draws charts).
- `FINDINGS.md` — numbered sections `### 1.` … `### 10.` (:90–:339), then "What this means" :366, "What this
  does not show" :378, "Next" :391, "Reproduce" :400. qwen-lora Q14 adds section 11 and word-vectors may add
  more: use the next free number at the time of this task.
- Conflicts: qwen-lora Q02 (conditional) and Q14 edit `build_site.py`, `template.html`, `FINDINGS.md`;
  word-vectors write-up tasks may too. Do not run in parallel with them.

## Files touched
- `scripts/build_site.py` — edit (`d2_layers()` → `data["d2_layers"]`)
- `site/template.html` — edit (one hidden section `layersPanel`, a `drawLayers` using `lineChart`)
- `site/index.html` — regenerated
- `FINDINGS.md` — edit (new numbered section; one line under "Reproduce": `python -m scripts.run_layers`)

## Steps
- [ ] `d2_layers()` in `build_site.py`: read `layers.csv` if present, return
      `{model: {"blocks": [...], "photo": {lang: [top1...]}, "en": {lang: [top1...]}, "ci": {...}}}`, else
      `None`; `main` sets `data["d2_layers"] = d2_layers()` (not `layers`: `vlm()` already nests a `layers` key).
- [ ] Template: section after `vlmPanel`, model picker (3 models), two `lineChart`s (word → photos,
      word → English word), dashed chance line at 0.02; one paragraph saying what a block is and that the
      last block equals the Part I scoreboard.
- [ ] `.venv/bin/python -m scripts.build_site`; open `site/index.html` text with Read and check the
      section's data is present.
- [ ] `FINDINGS.md`: section "Where in the network (SPEC D2)": table per model x language (es, fr, ru, en
      at minimum): first block whose `ci_low` > 0.02, last-block `top1` [ci]; two to four plain sentences on
      where `<lang>_photo` rises versus `<lang>_en`; one limit line (one rendering per word, 50 concepts).
- [ ] Run the `verify-findings` skill, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- The results page shows the D2 section with data for all three models; old sections unchanged.
- `FINDINGS.md` has the section; every number matches `layers.csv`.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site \
  && grep -c '"d2_layers":{' site/index.html && grep -n 'id="layersPanel"' site/template.html \
  && grep -n "SPEC D2" FINDINGS.md && grep -n "scripts.run_layers" FINDINGS.md
```

Expected: tests pass, `site/index.html (… KB)`, `1`, one template hit, one or more FINDINGS hits for each.

## Notes
2026-12-04 (Ahmet's Claude, for M005). FINDINGS section 12 "Where in the network the word reaches its
photos (SPEC D2)" with the onset table for DINOv3-H, CLIP-B/16 and Qwen, plus a Reproduce line. Every
table cell was checked by script against `layers.csv`, `layers_onset.csv` and Uffe's `vlm_layers.csv`
(0 mismatches). **Results-page section skipped** (ADR-ZL09 point 5; also Ahmet has uncommitted local edits
to `scripts/build_site.py` and `site/*`). So the `## Verification` lines for `d2_layers` and `layersPanel`
were not run; the FINDINGS greps pass.
