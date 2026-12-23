# Text-rate experiment — State

Last updated: 2026-12-23
Last session ended: **T05 done (2026-12-23). Gate PASS.** English rank-1 r50 − r00 per seed +0.74 / +0.80 / +0.73; pooled +0.756, 95% class-bootstrap [0.586, 0.867]. English by rate 0.13 / 0.20 / 0.73 / 0.88; Russian rise only on the five look-alikes; scrambled English up to about 0.39. `scripts/textrate_summary.py` wrote `textrate_metrics.csv`, `textrate_gate.csv`, `textrate_trend.png`.
Prior: **All 15 runs done (2026-12-23).** Last 4 (r05-s2, r20-s1, r20-s2, r50-s2) on a Colab T4 with the one notebook, about 5 min each; r20-s1 retrained from scratch (bad checkpoint, see T04 Notes). T05 can start: summary + gate.
Prior: **T04 follow-up, one notebook (2026-12-23, ADR-TR19).** 11 of 15 runs finished and copied into `results/ahmetsukrukilic/textrate/runs/` (r20-s0 from the Mac, photo_acc 0.904; the rest from two Drives; r00 CSVs byte-identical across Drives). A/B/C notebooks deleted; `textrate_colab.ipynb` trains the 4 left (r05-s2, r20-s1, r20-s2, r50-s2) in parallel, skipping runs committed in the repo.
Prior: **T04 follow-ups (2026-12-23).** Resume crashed on CUDA (rng state on GPU), fixed in 40827fd. Notebook split into `textrate_colab_A/B/C.ipynb` (disjoint run parts, three Colab sessions at once), written by `scripts/textrate_notebooks.py`. Grid on Drive: 5 of 15 runs done, r00-s2 mid-run. `r20-s0` training on the Mac (ADR-TR16, ADR-TR18; log `.downloads/textrate_B.log`, `bash .downloads/run_B.sh` resumes it); Colab does A, C and B (B = r20-s1, s2 only).
Prior: **T04 done (2026-12-22).** `scripts/fetch_fonts.sh` (setup.sh calls it), `notebooks/textrate_colab.ipynb` (9 cells, `RUNS` list in the settings cell, `PUSH = False`), README line. Cells 3–5 checked on the Mac with smoke data. `feature/text-rate` pushed to GitHub at 549583b (2026-12-22).
(older) **T03 done (2026-12-22).** `scripts/textrate_train.py` (`ARCHS`, `TRAINERS`,
`TextRateTrain`, `train_supervised`, `evaluate`, `run`), 7 tests; suite 115 passed. Smoke on MPS: sup r50 and
untrained s0 both 360 rows. Resume after a stop equals an uninterrupted run (CPU, exact state_dict). Extra flag
`--device`; untrained rows have `train=untrained`, empty `rate`.
(older) **T02 done (2026-12-21).** `src/textrate.py` (constants, `text_subset`, `paste_word`,
`translit_ru`, `scramble`, `word_images`), `TEXTRATE_DIR` in config, 13 tests; suite 108 passed. Real Russian
look-alikes = the five ADR-TR07 expected. Contact sheet: all pasted words readable.
(older) **T01 done (2026-12-21).** `scripts/textrate_fetch.py` + 6 tests. Train shards turned
out sorted by label, so `--max-shards 1` gave one class; owner chose `--per-class N` and footer-located
shards (ADR-TR15). Smoke `--per-class 30`: 30 train / 50 val per class, 0 shards left, suite 95 passed. Full
Colab fetch needs only about 9–11 of 40 shards.

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`T{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**T08 — Write-up in FINDINGS.md.** Depends on T05 (done). Read T05's Notes for the numbers and gate verdict.

## Environment

- `.venv` exists on the Mac; run `.venv/bin/python -m ...` from the repo root.
- Fonts are in `data/fonts/` on the Mac (gitignored; `bash scripts/setup.sh` fetches them).
- ImageNet val shards are already in `.downloads/imagenet_val/` on the Mac.
- Branch: create `feature/text-rate` from `main` before the first commit if it does not exist
  (`git switch -c feature/text-rate` or `git switch feature/text-rate`).
- Colab: the owner runs the notebook (T04 onward). A session cannot run Colab itself.

## Open blockers / decisions for the user

- None. T05's gate passed (2026-12-23), so the T06 backlog trigger below is now the owner's call.

## Task ledger (T01–T08)

Statuses: todo → in_progress → done → (blocked if waiting on user; retired if dropped by an ADR).
`Depends on`: only tasks whose code this one needs — not "comes after".

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| T01 | Data prep script `scripts/textrate_fetch.py` | | done | — |
| T02 | Pasting and word images `src/textrate.py` | | done | — |
| T03 | Train and eval script `scripts/textrate_train.py` | | done | T01, T02 |
| T04 | Colab notebook and `scripts/fetch_fonts.sh` | | done | T03 |
| T05 | Untrained baseline, 12-run grid, summary, gate | | done | T04 |
| T06 | ViT-Small confirm (gated) | | retired | T05 |
| T07 | SimCLR ResNet-18 (gated) | | retired | T05 |
| T08 | Write-up in FINDINGS.md | | todo | T05 |

T06 and T07 retired 2026-12-23 (ADR-TR17, owner: skip ViT and SimCLR); T08 covers the ResNet-18 grid only.

## Critical path

T01 + T02 → T03 → T04 → T05 (owner runs Colab) → T08.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Bring back T06 (ViT-Small)** — trigger: owner decides after T05's gate (2026-12-23: "lets wait for now"). Cost estimate: 6 trained runs × 150 epochs, about 2 h each on Colab, about 12 h in all (8 h each on the Mac, not worth it). Revive with a new ADR superseding ADR-TR17 for T06 only; code step can run before the gate.
- **Russian pasted alongside English** — trigger: T05 shows English reading and the team wants the
  "reads the languages it saw" claim tested directly.
- **Lower rates (1%)** — trigger: 5% already gives clear reading, so the onset lies below 5%.
- **Mirrored or cropped text** (paste before augmentation) — trigger: a reviewer asks how realistic the
  pasting is.
