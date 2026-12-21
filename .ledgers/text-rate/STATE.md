# Text-rate experiment — State

Last updated: 2026-12-21
Last session ended: **T01 done (2026-12-21).** `scripts/textrate_fetch.py` + 6 tests. Train shards turned
out sorted by label, so `--max-shards 1` gave one class; owner chose `--per-class N` and footer-located
shards (ADR-TR15). Smoke `--per-class 30`: 30 train / 50 val per class, 0 shards left, suite 95 passed. Full
Colab fetch needs only about 9–11 of 40 shards.
Prior: Ledger written, no task started. Planned with the owner on 2026-12-21: CNN
(ResNet-18) from random weights, 10 of the paper's 50 classes, English class words pasted into training
photos at 0, 5, 20, 50% × 3 seeds, word images tested in English, Russian and scrambled English (ADR-TR14) with the paper's centered-cosine
rank-1. Untrained baseline first (owner's request). ViT-Small and SimCLR follow-ups gated on ADR-TR11. All
training on Colab Pro. Facts checked while planning: HF train split = 40 shards, 17.6 GB (sorted by label, ADR-TR15); repo is public
(Colab clones without a token); `src/spelling.py` gives 0.0 for Cyrillic, hence `translit_ru` (ADR-TR07);
all four test fonts cover Cyrillic; `pytest -q tests`: 89 passed.

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`T{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**T02 — Pasting and word images `src/textrate.py`** (this repo). No dependencies. T02's test checks
`CLASSES` against the seed-0 draw; `scripts.textrate_fetch.classes_from_manifest` gives the same list.
Trap: the Mac has about 26 GB free; smoke data is `--per-class 30` (ADR-TR15), never full classes locally.

## Environment

- `.venv` exists on the Mac; run `.venv/bin/python -m ...` from the repo root.
- Fonts are in `data/fonts/` on the Mac (gitignored; `bash scripts/setup.sh` fetches them).
- ImageNet val shards are already in `.downloads/imagenet_val/` on the Mac.
- Branch: create `feature/text-rate` from `main` before the first commit if it does not exist
  (`git switch -c feature/text-rate` or `git switch feature/text-rate`).
- Colab: the owner runs the notebook (T04 onward). A session cannot run Colab itself.

## Open blockers / decisions for the user

- **T05 needs the owner** to run `notebooks/textrate_colab.ipynb` on Colab Pro after T04 is merged into
  `feature/text-rate`. For the optional push cell, the owner adds Colab secrets `GH_TOKEN`, `GIT_NAME`,
  `GIT_EMAIL`.

## Task ledger (T01–T08)

Statuses: todo → in_progress → done → (blocked if waiting on user).
`Depends on`: only tasks whose code this one needs — not "comes after".

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| T01 | Data prep script `scripts/textrate_fetch.py` | | done | — |
| T02 | Pasting and word images `src/textrate.py` | | todo | — |
| T03 | Train and eval script `scripts/textrate_train.py` | | todo | T01, T02 |
| T04 | Colab notebook and `scripts/fetch_fonts.sh` | | todo | T03 |
| T05 | Untrained baseline, 12-run grid, summary, gate | | todo | T04 |
| T06 | ViT-Small confirm (gated) | | todo | T05 |
| T07 | SimCLR ResNet-18 (gated) | | todo | T05 |
| T08 | Write-up in FINDINGS.md | | todo | T05 |

T08 also covers T06 and T07 if they ran; it does not wait for them if they are `blocked` by the gate.

## Critical path

T01 + T02 → T03 → T04 → T05 (owner runs Colab) → T08.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Russian pasted alongside English** — trigger: T05 shows English reading and the team wants the
  "reads the languages it saw" claim tested directly.
- **Lower rates (1%)** — trigger: 5% already gives clear reading, so the onset lies below 5%.
- **Mirrored or cropped text** (paste before augmentation) — trigger: a reviewer asks how realistic the
  pasting is.
