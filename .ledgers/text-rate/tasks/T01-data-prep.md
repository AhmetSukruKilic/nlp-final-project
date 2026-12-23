# T01 — Data prep script `scripts/textrate_fetch.py`
REPO: this · Depends: — · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> okay so i mean we can test that assumption by training vit we will check whether it sees dog or not dog then once we see it understands we gonna test it with dog text

> i have access to colab

Training needs about 1,300 photos per class; the repo has 20. This task writes the script that pulls all
train photos of the 10 classes (ADR-TR01) from the ImageNet train split, and all 50 val photos per class
for evaluation (ADR-TR02). It runs on Colab for real (T04 calls it) and on the Mac with one shard for
smoke tests. T02 owns the class list constant; to avoid a dependency, this script reads the 10 classes from
the manifest with the same seed-0 draw and T02's test checks both agree.

## Before / After

| | Today | After this task |
|---|---|---|
| Getting training photos for the 10 classes | Not possible from the repo; only 20 val photos per class on disk | `python -m scripts.textrate_fetch --out DIR` writes `train.npz` (about 13k photos) and `val.npz` (500 photos) |
| Smoke data on the Mac | none | `--max-shards 1` gives about 30 train photos per class in a few minutes, deleting the shard after |
| Disk use | n/a | At most one train shard (about 0.45 GB) on disk at a time; shards deleted after reading |

**Unchanged on purpose:** `scripts/fetch_photos.py`, `data/photos/` and its manifest, `src/config.py`.

## Non-negotiables
- Only `split=train` shards go into `train.npz`; only the two val shards into `val.npz`. Never mix.
- Each train shard is deleted right after it is read (disk on the Mac and Colab).
- Images stored as uint8 256×256×3 exactly as decoded (source is already 256×256); no resizing, no crop.
- Labels are 0–9 in sorted class order. Check `names[imagenet_index]` against the manifest's class name
  the way `scripts/fetch_photos.py` does, and fail loudly on mismatch.
- No pixels committed. `fetch_meta.json` stays in the output folder, not in `results/`.

## Context (anchors)
- `scripts/fetch_photos.py` `main` :26 — reading pattern: `hf_hub_download(IMAGENET_REPO, f, repo_type="dataset", local_dir=...)`,
  `pq.ParquetFile`, label names from `files[0].schema_arrow.metadata[b"huggingface"]` →
  `["info"]["features"]["label"]["names"]`, the index check. Check how it decodes the `image` column and
  copy that.
- `src/config.py` — `IMAGENET_REPO` :43, `IMAGENET_VAL_FILES` :44, `DOWNLOAD_DIR` :40, `PHOTO_MANIFEST` :39.
- Train shard names: `data/train-{i:05d}-of-00040.parquet`, i = 0..39 (HF API, 2026-12-21).
- `.downloads/imagenet_val/` on the Mac already holds the val shards (hf_hub_download reuses them).
- ADR-TR01 (class draw), ADR-TR02 (file layout).

## Files touched
- `scripts/textrate_fetch.py` — create
- `tests/test_textrate_fetch.py` — create

## Steps
- [x] Function `classes_from_manifest(manifest) -> list[dict]`: the seed-0 draw of ADR-TR01, sorted by word,
      each `{word, imagenet_index}`. Assert it equals accordion, acorn, backpack, bikini, castle, crib, jay,
      leopard, pelican, scorpion.
- [x] Function `select_rows(labels: np.ndarray, index_to_label: dict[int, int], limit: int | None) -> list[tuple[int, int]]`
      returning `(row, label)` pairs in file order (limit per class for val = 50).
- [x] CLI: `--out` (default `DOWNLOAD_DIR / "textrate"`), ~~`--max-shards N` (default 40)~~ `--per-class N`
      (ADR-TR15: shards are sorted by label; the shards holding the classes are found from parquet footers),
      `--shards 0,1,…` (optional explicit list), `--keep-shards` (debug only). Read each train shard with only the `label`
      column first, then the image rows needed (`pq.ParquetFile.read_row_group` or `read(columns=...)` then
      take), decode with PIL to uint8, append; delete the shard file and its HF cache copy.
- [x] Val: first 50 rows per class across the two val shards in file order.
- [x] Write `train.npz`, `val.npz` with `np.savez` (uncompressed: faster load) and `fetch_meta.json`
      (`classes`, per-class counts for train and val, shards read, sha256 of each npz, UTC time).
- [x] Print a per-class count table at the end.
- [x] Tests (named): `test_classes_from_manifest_seed0` (real `data/photos/manifest.json`, expected list);
      `test_select_rows_keeps_only_classes` (synthetic labels with other classes → only mapped ones returned, labels remapped 0–9);
      `test_select_rows_limit_per_class` (limit 2 → at most 2 per class, file order kept);
      `test_select_rows_empty` (no matching labels → empty list, no error).

## Definition of done
- On the Mac, the smoke command writes `train.npz` with 10 classes present, every count > 0, images
  `(N, 256, 256, 3) uint8`, and `val.npz` with exactly 50 per class.
- No train shard remains under `.downloads/` after the run.
- `git status` shows only the two new files.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate_fetch.py && \
.venv/bin/python -m scripts.textrate_fetch --per-class 30 --out .downloads/textrate_smoke && \
.venv/bin/python -c "
import numpy as np; t=np.load('.downloads/textrate_smoke/train.npz'); v=np.load('.downloads/textrate_smoke/val.npz')
print(t['images'].shape, t['images'].dtype, np.bincount(t['labels'], minlength=10)); print(v['images'].shape, np.bincount(v['labels'], minlength=10))
assert t['images'].shape[1:]==(256,256,3) and (np.bincount(t['labels'],minlength=10)>0).all() and (np.bincount(v['labels'],minlength=10)==50).all()" && \
find .downloads -name 'train-*.parquet' | wc -l
```
Expected: tests pass; train counts all > 0 (30 each); val counts all 50; the last line prints `0`.

## Notes
- **Plan fact was wrong:** train shards are sorted by label (shard 0 = labels 0–24, 32,030 rows), not mixed.
  The first smoke run with `--max-shards 1` gave 1,300 `jay` photos and nothing else. Owner chose a
  per-class cap (ADR-TR15). The verification command now uses `--per-class 30`; the Before/After row
  "`--max-shards 1` gives about 30 per class" no longer applies (kept as written).
- **What the script does:** reads the 40 train footers (row-group `label` min/max, about 1 s each after
  connecting) via `HfFileSystem`, downloads only the shards holding the 10 classes to
  `.downloads/imagenet_train/`, deletes each right after reading (and the folder at the end). Val reuses
  `.downloads/imagenet_val/`. Class-name check uses `load_class_names()` (the manifest has no `class_name`).
- **Extra functions and tests:** `shard_label_ranges`, `shards_for`, `cap_rows` (cap counted across shards,
  a class split over two shards is capped once); tests `test_shards_for_sorted_ranges`,
  `test_cap_rows_counts_across_shards` besides the four named ones.
- **Verification (2026-12-21):** 6 tests passed; smoke read shards 0, 2, 5, 11, 16, 17, 19, 20, 39; train
  `(300, 256, 256, 3) uint8`, 30 per class; val 50 per class; 0 train shards left. Full suite: 95 passed.
- **For T04:** the full Colab fetch downloads about 9–11 shards (about 4–5 GB) instead of 40.
