# T06 — ViT-Small confirm (gated)

> **Retired 2026-12-23 by ADR-TR17** (owner: "skip vit and simclr parts"). Kept as a record; do not execute.

REPO: this · Depends: T05 · Status: retired
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> do both we might first need to check as baseline before training too

> okay so i mean we can test that assumption by training vit we will check whether it sees dog or not dog then once we see it understands we gonna test it with dog text

DINOv3-H is a ViT; the main result uses a CNN. This task checks the trend holds for a ViT: add
`--arch vit_s` to the training script, then the owner runs untrained, r00 and r50 × seeds 0–2 on Colab.
Starts only if T05's gate passed (ADR-TR11). T07 is the sibling for the training-signal gap.

## Before / After

| | Today | After this task |
|---|---|---|
| "Is it just CNNs?" | Unknown | `vit_s` rows in `textrate_metrics.csv`: untrained, r00, r50 × 3 seeds, same metric |
| Training script | ResNet-18 only | `--arch vit_s` trains `timm` `vit_small_patch16_224` from random weights; features = class token before the head |

**Unchanged on purpose:** ResNet-18 runs and their files; the ResNet-18 code path's behaviour.

## Non-negotiables
- Only if STATE.md records the T05 gate as passed. Otherwise set this task `blocked` and stop.
- `timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=10)`.
- Settings fixed before running, written as a new ADR (next free ADR-TR number) in this task:
  AdamW, lr 5e-4 × batch/512, weight decay 0.05, 10 warm-up epochs, cosine, 150 epochs, batch 256, same
  augmentation and pasting as ResNet-18. ADR-TR13 applies: if r00 photo_acc < 0.40, one change decided on
  photo accuracy only.
- Summary script handles more than one arch without changing ResNet-18 numbers (test pins this).

## Context (anchors)
- `scripts/textrate_train.py` (T03) — `ARCHS`, `TRAINERS`, `build_resnet18`, `train_supervised`.
- `notebooks/textrate_colab.ipynb` (T04) — `RUNS` variable.
- `scripts/textrate_summary.py` (T05).
- `requirements.txt` — `timm>=1.0.20` already listed.

## Files touched
- `scripts/textrate_train.py` — edit (add `build_vit_s`, optimizer choice per arch)
- `tests/test_textrate_train.py` — edit
- `scripts/textrate_summary.py` — edit (only if it assumes one arch)
- `tests/test_textrate_summary.py` — edit (only if the summary changes)
- `notebooks/textrate_colab.ipynb` — edit (`RUNS` gets the 9 vit_s runs)
- `.ledgers/text-rate/DECISIONS.md` — append ADR
- `results/ahmetsukrukilic/textrate/runs/vit_s-*` — add (from Colab, 9 runs × 2 files)
- `results/ahmetsukrukilic/textrate/textrate_metrics.csv`, `textrate_trend.png` — edit (regenerated)

## Steps
- [ ] Check the gate in STATE.md.
- [ ] Append the ViT ADR.
- [ ] Add `vit_s` to `ARCHS`; tests: `test_vit_s_random_init_and_feature_dim` (384-d), untrained run writes 360 rows.
- [ ] Add 9 runs to the notebook `RUNS`; owner runs them (blocker until the files arrive).
- [ ] Rerun the summary; check ResNet-18 rows are unchanged (`git diff` on those rows shows nothing).

## Definition of done
- 9 `vit_s` runs committed; metrics regenerated; ResNet-18 numbers identical to T05's.
- Notes give vit_s English rank-1 for untrained, r00, r50 with intervals and photo accuracy.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate_train.py tests/test_textrate_summary.py && \
ls results/ahmetsukrukilic/textrate/runs/vit_s-*.json | wc -l && \
.venv/bin/python -m scripts.textrate_summary && \
grep -c '^vit_s' results/ahmetsukrukilic/textrate/textrate_metrics.csv
```
Expected: tests pass; `9`; a non-zero count of vit_s rows.

## Notes
