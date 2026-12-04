# Zero-shot classification and layer-by-layer reading — State

Last updated: 2026-12-04
Last session ended: **Z01–Z03 done on branch `zeroshot-layers/d2` for M005, narrowed by ADR-ZL09**
(DINOv3-H and CLIP, word → photos, one figure with Qwen, onset table, FINDINGS section 12; site section
skipped). Last block reproduces `metrics.csv` exactly. 96 tests pass.
Prior: **Ledger written, no task started.** Planning only, no interrogation: SPEC Part II C
and D2 fix the method; gaps are ADR-ZL04 to ADR-ZL07 (proposed, see "Open blockers"). Starting point:
`main` at `e30ecd4`; 51 tests pass with `.venv/bin/python -m pytest -q tests`. Part I numbers this ledger
must reproduce are in `results/ahmetsukrukilic/core/metrics.csv` (centered `top1`, e.g. DINOv3-H
`en_photo` 0.70, `es_photo` 0.42). Two SPEC-vs-code mismatches found while planning: the 4,750 bridge
photos contain 750 of C's test photos (ADR-ZL04), and SPEC gives D1 and D2 one module (`src/why.py`,
ADR-ZL01).

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`Z{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**None for D2** (Z01–Z03 done, ADR-ZL09). Next eligible: Z04 or Z05 (part C), which M005 says to skip
for the report; pick only if the owner asks.

## Environment

- Mac: `.venv/` exists (torch 2.15, transformers 5.23, timm 1.0.31, scipy; **no scikit-learn** — write
  metrics with numpy). `bash scripts/setup.sh` recreates it, downloads fonts and the ImageNet val parquet
  (`.downloads/imagenet_val/data/validation-0000{0,1}-of-00002.parquet`, present on the owner's Mac).
- Part I photos: `data/photos/<word>/NN.png` (gitignored; `python -m scripts.fetch_photos` recreates them
  from the committed manifest's sample — never change `N_CONCEPTS` to do it).
- Model weights (DINOv3-H via timm, `openai/clip-vit-base-patch16`) are in the Hugging Face cache on the
  owner's Mac. Unit tests must not download anything.
- Runs longer than a few minutes go in the background (`run_in_background`); wait for the notification.

## Open blockers / decisions for the user

- **External dependency: word-vectors E0 (MUSE dictionaries)** = `.ledgers/word-vectors/` task W02
  (`src/vocab.py`, `scripts/build_vocab.py --fetch-only`). Our minimal interface is ADR-ZL08
  (`src.vocab.load_muse("en", l, "full")`, `.downloads/muse/en-{es,fr,ru}.txt`), **to reconcile with
  word-vectors' E0 contract before Z06 starts**. At planning time W02's frozen contract (ADR-WV02) matches
  it. Unblocks Z06 (and so Z08, Z09).
- **Confirm proposed ADRs** (owner): ADR-ZL04 (centering set = 800 non-paper classes x 5, not the literal
  4,750 bridge photos), ADR-ZL05 (covered-subset candidates, label centering, ties, never-predicted
  precision 0), ADR-ZL06 (first MUSE target in file order), ADR-ZL07 (CLIP text baseline: projected
  features, raw cosine, English only). Unblocks Z07 (and so Z08). A different choice = a superseding ADR
  before Z07.

## Task ledger (Z01–Z09)

Statuses: todo → in_progress → done → (blocked if waiting on user).
`Repo`: blank = this repo.
`Depends on`: only tasks whose code this one needs — not "comes after". `ext:` = another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Z01 | Every block's class token from `src/embed.py` | | done | — |
| Z02 | D2 run: rank-1 share at every block (narrowed, ADR-ZL09) | | done | Z01 |
| Z03 | D2 write-up: FINDINGS section (site skipped, ADR-ZL09) | | done | Z02 |
| Z04 | Zero-shot metrics module | | todo | — |
| Z05 | 200-class photo manifest and centering set | | todo | — |
| Z06 | Class labels in es, fr, ru from MUSE | | todo | ext: word-vectors E0 |
| Z07 | Fix C's open method details in SPEC | | blocked | — (owner confirms ADR-ZL04–07) |
| Z08 | C run: zero-shot classification and retrieval | | todo | Z04, Z05, Z06, Z07 |
| Z09 | C write-up: FINDINGS section and results-page table | | todo | Z08 |

## Cross-ledger file conflicts (do not run these in parallel)

| Our task | Shared file | Other ledger's tasks |
|---|---|---|
| Z01 | `src/embed.py`, `tests/test_embed.py` | word-vectors: none at planning time (W01, W02 checked; re-check later W tasks for the vision-vector cache). qwen-lora: none edit it, but Q10 edits `src/vlm.py`, which imports `pick_device` — keep `pick_device` unchanged |
| Z02, Z07 | `SPEC.md` | qwen-lora Q01, Q14; word-vectors W01; vlm-completion V01 |
| Z03, Z09 | `FINDINGS.md`, `scripts/build_site.py`, `site/template.html`, `site/index.html` | qwen-lora Q02 (conditional), Q14 (`FINDINGS.md`, site); word-vectors write-up tasks |
| Z06 | imports `src/vocab.py` (no edit) | word-vectors W02 creates it — Z06 must not edit it, and starts only after W02 is done |
| Z03, Z09 | each other (same site files) | — run Z03 and Z09 one after the other |

vlm-completion V02 edits `src/config.py`; no Z task edits it. None of our tasks edit `.gitignore`, `requirements.txt`, `scripts/setup.sh`, `README.md`, `src/vlm.py`,
`scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/run_conflict.py` (qwen-lora's files).

## Critical path

D2: Z01 → Z02 → Z03. C: (owner confirms ADRs → Z07) + (word-vectors E0 → Z06) + Z04 + Z05 → Z08 → Z09.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **README layout lines for `src/layers.py`, `src/zeroshot.py`, the new scripts and `data/zeroshot/`** —
  deferred because qwen-lora Q04/Q08/Q14 edit `README.md`. Trigger: qwen-lora Q14 is done (or the owner
  asks).
- **CLIP text encoder with es/fr/ru names** ("a photo of a {name}" in English vs a translated prompt) —
  trigger: owner asks for multilingual CLIP comparison after Z08.
- **D2 for C** (classification accuracy per block) — trigger: Z02 shows a clear block where meaning appears
  and the owner wants it on 200 classes.
- **Rest of Z02 (ADR-ZL09 skipped it):** `<lang>_en` per block, `untrained_vitb`, `layers_<model>.png` —
  trigger: owner wants form vs meaning per block after the report.
- **D2 results-page section** (`d2_layers` in `build_site.py`, `layersPanel`) — skipped by ADR-ZL09;
  trigger: owner wants it on the site.
- **Reuse `bridge_dinov3_h.npz` rows for the centering set** to save about 10 minutes of DINOv3-H — trigger:
  Z08's run time is a problem.
