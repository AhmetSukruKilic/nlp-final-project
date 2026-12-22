# T07 — SimCLR ResNet-18 (gated)

> **Retired 2026-12-23 by ADR-TR17** (owner: "skip vit and simclr parts"). Kept as a record; do not execute.

REPO: this · Depends: T05 · Status: retired
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> do both we might first need to check as baseline before training too

> no dino was only image no captions at all

DINOv3 learned without labels. In the supervised runs the class label forces photo and pasted word
together, so a reviewer can say the labels did the linking. This task trains the same ResNet-18 with
SimCLR (no labels at all) at r00 and r50 × seeds 0–2 and applies the same centered-cosine word test.
Starts only if T05's gate passed. T06 is the sibling for the architecture gap.

## Before / After

| | Today | After this task |
|---|---|---|
| "Do labels create the link?" | Unknown | `resnet18-simclr-r00/r50-s*` rows: English rank-1 with no labels used in training |
| Training script | Supervised only | `--train simclr` trains with two augmented views per photo and the NT-Xent loss; no label is read during training |
| Photo accuracy for SimCLR | n/a | Linear probe (logistic regression on frozen features) trained on train-split features, scored on val photos |

**Unchanged on purpose:** supervised runs and their files; `paste_word` and `text_subset`.

## Non-negotiables
- Only if STATE.md records the T05 gate as passed. Otherwise set this task `blocked` and stop.
- Labels are not passed to the SimCLR training loop at all (a test asserts the loader yields no labels).
  The text subset still uses labels to pick which word to paste — that is the word printed on the photo,
  not a training signal.
- Each view of a text photo gets its own paste with a fresh appearance (same word).
- Settings fixed before running, as a new ADR in this task: projection head 512→512→128, temperature 0.2,
  batch 512, LARS or SGD lr 0.3 × batch/256 with cosine, weight decay 1e-6, 200 epochs, augment = crop
  scale 0.2–1, flip, colour jitter 0.4/0.4/0.4/0.1 with p 0.8, grayscale p 0.2, Gaussian blur p 0.5;
  pasting after these. Linear probe: `sklearn.linear_model.LogisticRegression(max_iter=2000)` on
  standardised features of up to 300 train photos per class. `scikit-learn` is a new dependency: add it to
  `requirements.txt` in this task.
- `head_pred`, `head_hit` left empty for SimCLR rows.

## Context (anchors)
- `scripts/textrate_train.py` (T03) — `TRAINERS`, dataset class, `evaluate`.
- `notebooks/textrate_colab.ipynb` (T04) — `RUNS`.
- `scripts/textrate_summary.py` (T05).

## Files touched
- `scripts/textrate_train.py` — edit (`train_simclr`, two-view dataset, linear probe)
- `tests/test_textrate_train.py` — edit
- `scripts/textrate_summary.py` — edit (empty head columns, probe accuracy)
- `tests/test_textrate_summary.py` — edit
- `notebooks/textrate_colab.ipynb` — edit (`RUNS` gets 6 SimCLR runs)
- `requirements.txt` — edit (`scikit-learn>=1.4`)
- `.ledgers/text-rate/DECISIONS.md` — append ADR
- `results/ahmetsukrukilic/textrate/runs/resnet18-simclr-*` — add (6 runs × 2 files)
- `results/ahmetsukrukilic/textrate/textrate_metrics.csv`, `textrate_trend.png` — edit (regenerated)

## Steps
- [ ] Check the gate in STATE.md. Append the SimCLR ADR.
- [ ] Two-view dataset and NT-Xent loss; tests: `test_ntxent_identical_views_low_loss` vs shuffled views higher (negative case);
      `test_simclr_loader_has_no_labels`; `test_simclr_text_views_paste_independently`.
- [ ] Linear probe and `photo_acc` in the json; SimCLR untrained is the same as `resnet18-untrained` (no new run).
- [ ] Add 6 runs to `RUNS`; owner runs them (blocker until files arrive).
- [ ] Rerun the summary; supervised rows unchanged.

## Definition of done
- 6 SimCLR runs committed; metrics regenerated; supervised numbers unchanged.
- Notes give SimCLR English rank-1 for r00 and r50 with intervals, and probe accuracy.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate_train.py tests/test_textrate_summary.py && \
ls results/ahmetsukrukilic/textrate/runs/resnet18-simclr-*.json | wc -l && \
.venv/bin/python -m scripts.textrate_summary && \
grep -c 'simclr' results/ahmetsukrukilic/textrate/textrate_metrics.csv
```
Expected: tests pass; `6`; a non-zero count of simclr rows.

## Notes
