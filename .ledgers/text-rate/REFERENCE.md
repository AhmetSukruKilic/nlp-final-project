# Text-rate experiment — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-12-21
(`main` at af8fd13, `pytest -q tests`: 89 passed). If reality diverges, trust the code and fix this file.

## What the repo is

The paper project: does a vision model put the written word "tiger" (and its translations) near photos of
tigers? Part I result: DINOv3-H, image-only, matches 70% of 50 English word images to the right class
(chance 2%). This ledger tests *why*, by training small models on photos with words pasted in. Read
`FINDINGS.md` sections 1–3 for the result being explained.

## Machines

| where | what | notes |
|---|---|---|
| Mac (owner's) | Apple M4 Pro, 48 GB, PyTorch 2.x with MPS, `.venv` | Code, tests, smoke runs, summary. Disk is tight: about 26 GB free, so never download all 40 train shards here. |
| Colab Pro | A100 or L4, owner runs the notebook | All real training (ADR-TR12). `/content` is wiped per session; checkpoints and results go to Google Drive. |

## Commands

```bash
.venv/bin/python -m pytest -q tests                       # whole suite, about 70 s (T03 tests run ResNet-18 on CPU), no downloads
.venv/bin/python -m pytest -q tests/test_textrate.py      # this ledger's tests (after T02)
# smoke data (T01): 30 train photos per class; downloads the shards holding the classes one at a time
# (train shards are sorted by label, ADR-TR15), at most one (about 0.45 GB) on disk at once
.venv/bin/python -m scripts.textrate_fetch --per-class 30 --out .downloads/textrate_smoke
# smoke train (T03): 1 epoch on the smoke data, MPS
.venv/bin/python -m scripts.textrate_train --data .downloads/textrate_smoke --arch resnet18 --train sup \
    --rate 50 --seed 0 --epochs 1 --ckpt-dir .downloads/textrate_smoke/ckpt
# summary (T05)
.venv/bin/python -m scripts.textrate_summary
```

Run everything from the repo root as `.venv/bin/python -m ...`. On Colab: `python -m ...` from the clone.

## Key code anchors (existing code: call, do not change)

- `src/config.py`
  - `results_user()` :14 — results folder name; `$RESULTS_USER` wins. Owner = `ahmetsukrukilic`.
  - `RESULTS_DIR` :29, `CORE_DIR` :30, `EMBEDDINGS_DIR` :31 — T02 adds `TEXTRATE_DIR = RESULTS_DIR / "textrate"`.
  - `DATA_DIR` :12, `PHOTO_MANIFEST` :39, `DOWNLOAD_DIR` :40 (`.downloads/`, gitignored).
  - `IMAGENET_REPO` :43, `IMAGENET_VAL_FILES` :44 — HF dataset `benjamin-paine/imagenet-1k-256x256`.
    Train shards: `data/train-000NN-of-00040.parquet`, NN = 00–39, **sorted by label** (about 25 classes
    per shard, 32,030 rows), so the 10 classes live in a handful of shards (ADR-TR15).
  - `IMG_SIZE` :47 = 224, `MAX_TEXT_WIDTH` = 200, `FONT_SIZE` :62, `N_PERM` :64, `N_BOOT` :65, `SEED` :66.
- `scripts/fetch_photos.py` `main` :26 — how to read the parquet: `hf_hub_download(..., repo_type="dataset")`,
  `pq.ParquetFile`, label names from `schema_arrow.metadata[b"huggingface"]`, image bytes in column
  `image` (dict with `bytes`). Copy the pattern, do not import it.
- `data/photos/manifest.json` — `concepts[i] = {word, wnid, imagenet_index, category}`; source of the
  ImageNet index per class (ADR-TR01).
- `src/concepts.py` `load_translations(lang)` :29 — `{english: translated}`; `"ru"` for Russian.
- `src/render.py` `render_word(text, font_path, font_size)` :13 — (224,224,3) uint8, black on white,
  centered, shrinks to `MAX_TEXT_WIDTH`. Word images in this ledger are made only with this.
- `src/compare.py` — `center` :8, `similarity(T, P, centered=True)` :21 (T and P must have the same number
  of rows: one word per class), `correct_ranks` :27, `topk_accuracy` :32, `bootstrap_ci(values, n_boot, seed)` :45,
  `permutation_pvalue(S, n_perm, seed)` :85.
- `src/spelling.py` `spelling_similarity(word, english)` :24 — returns 0.0 for any Cyrillic word.
- `scripts/run_core.py` `COGNATE` :39 = 0.5.
- `src/embed.py` `pick_device()` :13 — mps → cuda → cpu. Importing `src.embed` imports torch only.
- `scripts/setup.sh` :15–27 — font downloads (fonts are gitignored, so Colab must fetch them; T04 moves
  these lines into `scripts/fetch_fonts.sh`).

## New code this ledger adds (names fixed here so tasks agree)

| file | task | contents |
|---|---|---|
| `src/textrate.py` | T02 | `CLASSES`, `CLASS_INDEX` (word → ImageNet index), `TRAIN_FONTS`, `TEST_FONTS`, `TEST_SIZES`, `SCRAMBLED`, `TEST_LANGS = ("en", "ru", "en_scr")`, `text_subset(labels, rate, seed)`, `paste_word(img, word, rng)`, `translit_ru(word)`, `scramble(word, seed)`, `word_images(lang)` |
| `scripts/textrate_fetch.py` | T01 | writes `<out>/train.npz`, `<out>/val.npz`, `<out>/fetch_meta.json` |
| `scripts/textrate_train.py` | T03 | train + eval one run; writes `runs/<run_id>.csv` and `runs/<run_id>.json` |
| `notebooks/textrate_colab.ipynb` | T04 | Colab driver |
| `notebooks/textrate_colab_A/B/C.ipynb`, `scripts/textrate_notebooks.py` | T04 | same driver split in 3 disjoint parts for parallel sessions; the script writes all four notebooks |
| `scripts/fetch_fonts.sh` | T04 | font lines moved out of `setup.sh` |
| `scripts/textrate_summary.py` | T05 | `textrate_metrics.csv`, `textrate_gate.csv`, `textrate_trend.png` |
| `tests/test_textrate.py`, `tests/test_textrate_train.py` | T02, T03 | |

## Data files (never committed)

- `train.npz`: `images` uint8 (N, 256, 256, 3), `labels` int64 0–9 in `CLASSES` order, `src_file` (shard
  name), `src_row` (row in shard).
- `val.npz`: same keys, 50 per class, from the two val shards.
- Default location: `.downloads/textrate/` on the Mac (gitignored), `/content/textrate_data/` on Colab.

## Result files (committed, text only)

Under `results/<user>/textrate/` (`src.config.TEXTRATE_DIR`):

- `runs/<run_id>.csv` — one row per word image (360 = 3 test languages × 120; `lang` ∈ `en`, `ru`, `en_scr`): `run_id, arch, train, rate, seed, epochs, lang, font,
  font_seen, size, word, rank, hit, head_pred, head_hit` (`head_*` empty for SimCLR).
- `runs/<run_id>.json` — `run_id, arch, train, rate, seed, epochs, photo_acc, train_seconds, device,
  git_sha, n_train, n_text_photos, finished_utc`.
- `run_id` = `{arch}-{train}-r{rate:02d}-s{seed}` for trained runs (`resnet18-sup-r50-s0`) and
  `{arch}-untrained-s{seed}` for `--epochs 0`. `arch` = `resnet18`, `train` = `sup` (`vit_s`, `simclr` dropped with T06/T07, ADR-TR17).
- `textrate_metrics.csv`, `textrate_gate.csv`, `textrate_trend.png` — from T05.

## Conventions

- Tests: synthetic data, no downloads, no model weights; style of `tests/test_compare.py`.
- Never edit `src/compare.py`, `src/render.py`, `src/embed.py`, `src/spelling.py`, `scripts/run_core.py`.
  Adding constants to `src/config.py` is allowed (T02 only).
- Commit by file name, never `git add -A`. No ImageNet pixels, npz, checkpoints or `.downloads/` in git.
- Work on branch `feature/text-rate`; reach `main` only through a PR (README "Team rules").
- No AI attribution in commits or PRs.
