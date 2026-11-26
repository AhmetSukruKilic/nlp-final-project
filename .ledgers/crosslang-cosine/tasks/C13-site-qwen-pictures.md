# C13 — Results page: the Qwen picture path (C12)
REPO: this · Depends: C10, C12 · Status: done
Read first: STATE.md, then this.

## Goal
Owner's ask:

> can u add qwen to index.html too

C10 put the flow (text path, DINOv3-H picture path) on the results page. C12 added a second picture path drawn
from Qwen's layer-36 vector. This task shows C12 beside C08 in the same panel. Site only; FINDINGS.md has no C12
section yet (a separate write-up task if wanted).

## Before / After

| | Today | After this task |
|---|---|---|
| Results page, "Same concept, seven languages" | Flow figure and table (C09); picture path from DINOv3-H only | Plus a sub-section: the one-vector-two-decoders diagram, a C08 vs C12 table per step and pair group, labels right per language, crops (first 8 concepts) of both contact sheets |

**Unchanged on purpose:** every other panel; the C09 flow figure and table; FINDINGS.md; all CSVs.

## Files touched
- `scripts/build_site.py` — edit (`qwen_pictures`, `sheet_crop`, key `qwen` inside `crosslang()`; `None` when C12's files are missing)
- `site/template.html` — edit (`#qwenBox` inside `#crossPanel`, CSS, `drawQwen`)
- `site/index.html` — regenerated

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site && grep -c 'id="qwenBox"' site/index.html
```

## Notes
- 2026-11-26. Done in a separate worktree (`../project-c13`): the shared checkout had someone else's uncommitted
  site edits (a `nearest()` nearest-photo panel in `build_site.py` and `template.html`), left untouched.
- Table numbers equal C08/C12 CSV means (DINOv3 clean 0.10/0.11/0.07, Qwen clean 0.52/0.52/0.19; labels zh 0.02 →
  0.36). Rounding half-up as C10. Page checked in headless Chrome: section shown, tables and sheet crops render,
  `node --check` passes. Page size 2.7 MB (two inline sheet crops, ~350 KB each).
