# Z05 — 200-class photo manifest and centering set
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" → "Photos: the paper's 200
classes, 20 validation photos each (4,000 photos) … centered with the mean of a separate set of photos".

Pick, without writing a single pixel to disk, which parquet rows are C's 4,000 test photos and which are
the 4,000 centering photos, and commit that list as `data/zeroshot/manifest.json` (ADR-ZL03). Also provide
the reader Z08 uses to get the pixels. The shared Part I manifest is not touched.

## Before / After

| | Today | After this task |
|---|---|---|
| Photos for all 200 paper classes | only the 50 sampled classes, in `data/photos/` | a committed list `data/zeroshot/manifest.json`: 200 classes x 20 rows (`test`) and 800 non-paper classes x 5 rows (`centering`) |
| Getting the pixels | `scripts/fetch_photos.py` writes PNGs and rewrites the shared manifest | `read_rows(rows)` returns `(n,224,224,3)` uint8 from the parquet, center-cropped like Part I; nothing written |
| The 50 Part I classes | rows in `data/photos/manifest.json` | the same 20 rows each in the new manifest (checked) |
| Test photos in the centering set | — | none; no paper class either (ADR-ZL04, proposed) |

**Unchanged on purpose:** `data/photos/manifest.json`, `data/photos/`, `scripts/fetch_photos.py`,
`src/config.py`, `.gitignore`.

## Non-negotiables
- Never call `scripts.fetch_photos.main` (it deletes `data/photos/*/` and rewrites the shared manifest,
  `scripts/fetch_photos.py` :45–48, :77).
- No image files written anywhere. Only the JSON manifest is written, under `data/zeroshot/`.
- Same selection and crop rule as Part I: first N rows of the class in file order, file 0 then file 1;
  center crop 224 of 256; check the parquet label name equals `class_name` (as `fetch_photos` :37).
- ADR-ZL04 is proposed: build the centering list as written there; if the owner later picks otherwise, a
  superseding ADR changes only the `centering` key (rerun this script).

## Context (anchors)
- `scripts/fetch_photos.py` — download/open :28–32, label names :31, selection :34–43, crop :51, manifest
  shape :69–77 (copy the `source`, `split_files`, `crop` keys).
- `scripts/seed_check.py` — `read_photos` :29–46 (row-group reading pattern; it returns arrays per class
  but not the row numbers, so write a row-based reader instead of importing it).
- `src/concepts.py` — `load_class_names` :13 (200 rows, sorted by `word`).
- `src/config.py` — `DOWNLOAD_DIR` :40, `IMAGENET_REPO` :43, `IMAGENET_VAL_FILES` :44,
  `PHOTOS_PER_CONCEPT` :45, `IMG_SIZE` :47, `PHOTO_MANIFEST` :39.
- `scripts/generate.py` :42, :75 — the bridge recipe ADR-ZL04 adapts (5 per class).
- PLAN.md "Data and output contract" → `data/zeroshot/manifest.json` keys.

## Files touched
- `scripts/build_zeroshot_photos.py` — create (pure `select_rows(labels_per_file, classes, per_class)`,
  `read_rows(rows) -> np.ndarray`, `main` writing the manifest; docstring with the command)
- `tests/test_build_zeroshot_photos.py` — create
- `data/zeroshot/manifest.json` — create (committed)

## Steps
- [ ] `select_rows(labels_per_file, classes, per_class) -> {class: [{"file": f, "row": r}, ...]}`: first
      `per_class` rows of each class in file order; raises if a class has fewer.
- [ ] `read_rows(rows) -> (n,224,224,3) uint8` in the given order: open the two parquet files under
      `DOWNLOAD_DIR / "imagenet_val"`, read only the needed row groups, decode, check 256x256, center-crop.
- [ ] `main`: `test` = `select_rows(..., [200 paper indices], PHOTOS_PER_CONCEPT)` keyed by `word`;
      `centering` = `select_rows(..., [the 800 others], 5)` keyed by `str(imagenet_index)`; assert no
      overlap of classes; write `data/zeroshot/manifest.json` (`indent=1`, trailing newline) with `source`,
      `split_files`, `crop`, `per_class_test: 20`, `per_class_centering: 5`, `centering_rule` (one sentence
      citing ADR-ZL04), `test`, `centering`; print counts.
- [ ] Tests (synthetic label arrays, no parquet): order and per-class cut of `select_rows`, the file-0
      before file-1 rule, error on a short class; `read_rows` on a tiny parquet written in `tmp_path`
      (two 256x256 PNG-bytes rows) returns the centered 224 crop in the requested order.
- [ ] Run `python -m scripts.build_zeroshot_photos`; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- `data/zeroshot/manifest.json` lists 200 x 20 test rows and 800 x 5 centering rows, no class in both.
- The 50 Part I classes have exactly the rows of `data/photos/manifest.json`.
- `data/photos/manifest.json` byte-for-byte unchanged; no image file created.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import json
from src.concepts import load_class_names
z = json.load(open("data/zeroshot/manifest.json")); p = json.load(open("data/photos/manifest.json"))
names = {r["word"]: r["imagenet_index"] for r in load_class_names()}
assert set(z["test"]) == set(names) and all(len(v) == 20 for v in z["test"].values())
assert len(z["centering"]) == 800 and all(len(v) == 5 for v in z["centering"].values())
assert not {int(k) for k in z["centering"]} & set(names.values())
assert all(z["test"][w] == p["photos"][w] for w in p["photos"]), "Part I rows differ"
print("manifest ok:", sum(map(len, z["test"].values())), "test,", sum(map(len, z["centering"].values())), "centering")
EOF
git diff --exit-code -- data/photos/manifest.json && test -z "$(git status --porcelain -uall data/ | grep -vE 'data/zeroshot/manifest.json$')"
```

Expected: tests pass, `manifest ok: 4000 test, 4000 centering`, exit 0 (shared manifest unchanged, nothing
else new under `data/`).

## Notes
