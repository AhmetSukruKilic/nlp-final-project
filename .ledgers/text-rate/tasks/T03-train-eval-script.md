# T03 — Train and eval script `scripts/textrate_train.py`
REPO: this · Depends: T01, T02 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> yes do that also do we train cnn from scratch?

> do both we might first need to check as baseline before training too

One script trains one model at one text rate and seed from random weights, then measures it on the word
images with the paper's metric; with `--epochs 0` it measures the untrained model (ADR-TR10). This task
builds the supervised ResNet-18 path only. T06 adds `--arch vit_s`, T07 adds `--train simclr`; leave
clean extension points (an `ARCHS` dict and a `TRAINERS` dict) but do not implement them.

## Before / After

| | Today | After this task |
|---|---|---|
| Training one run | No code | `python -m scripts.textrate_train --data DIR --rate 20 --seed 1` trains ResNet-18 for 60 epochs and writes `runs/resnet18-sup-r20-s1.csv` and `.json` under `results/<user>/textrate/` |
| Untrained baseline | No code | `--epochs 0` writes `runs/resnet18-untrained-s1.csv` with the same columns, no train data needed |
| Colab disconnects mid-run | n/a | Rerunning the same command resumes from the last epoch checkpoint in `--ckpt-dir` and gives the same final weights as an uninterrupted run (same seed, deterministic on CPU) |
| A run already finished | n/a | Rerun skips training and only re-evaluates if `--force-eval`; otherwise exits with "done" |

**Unchanged on purpose:** every existing file; `src/textrate.py` is called, not edited.

## Non-negotiables
- `torchvision.models.resnet18(weights=None, num_classes=10)`; a test asserts no pretrained download is
  attempted (weights are random: two seeds give different conv1 weights).
- Val photos are never in a training batch. Train data comes only from `train.npz`.
- Pasting only on photos where `text_subset(labels, rate, seed)` is True, after crop and flip (ADR-TR05).
- Hyperparameters exactly as ADR-TR03; changing them requires a new ADR (ADR-TR13).
- Seed everything from `--seed`: numpy rng for subset and pasting, `torch.manual_seed`, DataLoader
  generator and worker seeds.
- Outputs only under `TEXTRATE_DIR / "runs"` (or `--out`); checkpoints only in `--ckpt-dir`, never in `results/`.

## Context (anchors)
- `src/textrate.py` (T02) — `CLASSES`, `text_subset`, `paste_word`, `word_images`, `TEST_FONTS`.
- `src/compare.py` — `similarity` :21 (`centered=True`), `correct_ranks` :27, `permutation_pvalue` :85.
- `src/embed.py` `pick_device` :13.
- `src/config.py` — `TEXTRATE_DIR` (T02), `N_PERM` :64, `SEED` :66.
- REFERENCE.md "Result files" — exact CSV columns and run id format.
- ADR-TR03 (training settings), TR05, TR08 (metric), TR10 (untrained).

## Files touched
- `scripts/textrate_train.py` — create
- `tests/test_textrate_train.py` — create

## Steps
- [x] Dataset class over `train.npz` in RAM: random-resized crop (scale 0.35–1) to 224, flip, paste if in
      subset (fresh rng per sample from `(seed, epoch, index)`), normalise. Eval transform: center crop 224
      of the 256 images; word images are already 224.
- [x] `ARCHS = {"resnet18": build_resnet18}` returning `(model, feature_fn)` where `feature_fn` gives the
      512-d pooled features; `TRAINERS = {"sup": train_supervised}`.
- [x] Supervised training loop per ADR-TR03 (SGD nesterov, lr 0.2 × batch/256, wd 5e-4, 3 warm-up epochs,
      cosine, 60 epochs, AMP on cuda only). Checkpoint (`model`, `optimizer`, `scheduler`, `scaler`,
      `epoch`, rng states) to `--ckpt-dir/<run_id>.pt` every epoch; resume if present.
- [x] `evaluate(model, feature_fn, val, device) -> (rows, photo_acc)`: class means of val features; for
      `lang in TEST_LANGS` (`en`, `ru`, `en_scr`) and each block of 10 from `word_images(lang)`, `S = similarity(words, means,
      centered=True)`, `ranks = correct_ranks(S)`; head argmax on word images and val photos.
- [x] Write `runs/<run_id>.csv` (REFERENCE columns) and `runs/<run_id>.json` (REFERENCE keys, `git_sha` from
      `git rev-parse --short HEAD` or `"unknown"`).
- [x] CLI: `--data`, `--arch resnet18`, `--train sup`, `--rate`, `--seed`, `--epochs` (default 60),
      `--batch-size 256`, `--workers` (default min(8, cpu count)), `--ckpt-dir`, `--out`, `--force-eval`,
      `--max-per-class` (smoke only). Untrained (`--epochs 0`) needs only `val.npz` and ignores `--rate`.
- [x] Tests (named, CPU, `--workers 0`, tiny synthetic npz written to `tmp_path`: 4 images per class at
      256×256, 2 epochs, batch 8): `test_untrained_run_writes_csv_and_json` (360 rows, columns exact);
      `test_run_id_format`; `test_random_init_differs_by_seed`;
      `test_resume_matches_uninterrupted` (1+1 epochs with resume equals 2 epochs: final state_dict equal on CPU);
      `test_val_never_in_training` (train set built from train.npz only: dataset length equals train count);
      `test_rank_hits_perfect_features` (monkeypatched feature_fn returning one-hot by label → every hit = 1).

## Definition of done
- Tests pass; full suite passes.
- Smoke run on the Mac (T01 smoke data, 1 epoch, MPS) finishes and writes both files with 360 CSV rows.
- Untrained smoke run writes `resnet18-untrained-s0` files.
- Smoke outputs are deleted afterwards or written to a scratch `--out`; nothing committed under `results/`.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate_train.py && .venv/bin/python -m pytest -q tests && \
.venv/bin/python -m scripts.textrate_train --data .downloads/textrate_smoke --rate 50 --seed 0 --epochs 1 \
  --ckpt-dir .downloads/textrate_smoke/ckpt --out .downloads/textrate_smoke/runs && \
.venv/bin/python -m scripts.textrate_train --data .downloads/textrate_smoke --seed 0 --epochs 0 \
  --out .downloads/textrate_smoke/runs && \
.venv/bin/python -c "
import pandas as pd, json
for r in ['resnet18-sup-r50-s0','resnet18-untrained-s0']:
    d=pd.read_csv(f'.downloads/textrate_smoke/runs/{r}.csv'); m=json.load(open(f'.downloads/textrate_smoke/runs/{r}.json'))
    print(r, len(d), d.groupby('lang').hit.mean().round(2).to_dict(), m['photo_acc'])
    assert len(d)==360 and set(d.lang)=={'en','ru','en_scr'}"
```
Expected: tests pass; two lines printed with 360 rows each. Numbers are meaningless at this size.

## Notes
2026-12-22, done.

- **Verification:** `tests/test_textrate_train.py` 7 passed; full suite 115 passed (108 + 7), about 66 s now
  (the three eval-running tests take about 50 s on CPU). Smoke on MPS: `resnet18-sup-r50-s0` (300 photos,
  150 with text, 1 epoch, 26 s) and `resnet18-untrained-s0`, 360 rows each, photo_acc 0.10 both (chance;
  meaningless at this size). Rerun printed "done"; `--force-eval` gave identical numbers. Smoke outputs
  stay in `.downloads/textrate_smoke/runs` (gitignored); smoke checkpoint deleted.
- **Randomness:** crop, flip and paste of photo i in epoch e use `np.random.default_rng((seed, e, i))`
  (crop, then flip, then `paste_word` draws, one Generator). RandomResizedCrop is re-implemented on that
  rng (torchvision's algorithm, PIL bilinear) so workers never touch torch's global rng. Shuffle order of
  epoch e: `torch.Generator().manual_seed(seed * 1_000_003 + e)`, a fresh DataLoader per epoch. So resume
  needs no data-loader state; the checkpoint still saves torch/numpy/python/cuda rng states.
- **Schedule:** LambdaLR stepped per batch: linear warm-up `(step+1)/warm` over 3 epochs, then cosine to 0.
  With fewer than 3 epochs (smoke, tests) the run is warm-up only. Weight decay on all parameters
  (ADR-TR03 names no exclusions). `drop_last` only when the last batch would hold one photo (BatchNorm).
- **Untrained rows:** `train` = `untrained`, `rate` empty in the CSV and `null` in the json, `n_train` 0.
- **`head_pred`** is the class word (`CLASSES[argmax]`), not the index.
- **Extra CLI flag `--device`** (default `pick_device()`): tests need CPU. Not in the task's flag list.
- **`--force-eval`** loads `<ckpt-dir>/<run_id>.pt` and refuses unless its epoch equals `--epochs`; it keeps
  `n_train`, `n_text_photos`, `train_seconds` from the old json. A finished checkpoint with no json just
  evaluates (training loop is a no-op).
- **Extra test** `test_dataset_paste_only_in_subset` (text only on subset photos; same (seed, epoch, i)
  gives the same sample). `run(args, stop_after=N)` is the test hook for a disconnect.
- **Colab note for T04:** a fresh DataLoader per epoch restarts workers each epoch; with fork on Linux the
  in-RAM npz is shared, so the cost is small. On macOS (spawn) many workers would copy the arrays.
- **Fix 2026-12-22 (found on Colab, T05):** resume crashed on CUDA with `TypeError: RNG state must be a
  torch.ByteTensor`: `torch.load(map_location=device)` moves the saved rng tensors to the GPU. `_set_rng_state`
  now calls `.cpu()` on them. The CPU-only resume test could not catch it; new test
  `test_rng_state_restores_after_load_to_gpu` (skips without cuda/mps). Resume checked on MPS end to end.
  Training math unchanged; runs resumed after this fix carry the newer `git_sha`.
