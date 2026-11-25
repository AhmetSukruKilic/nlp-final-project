# Zero-shot classification and layer-by-layer reading — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-11-25
(`main` at `e30ecd4`). If reality diverges, trust the code and fix this file.

## What the project is

A course project (HKU NLP). Part I (`SPEC.md` top, `FINDINGS.md` sections 1–5): do frozen vision models
put an image of a written word near photos of the thing, in 7 languages? 50 concepts sampled from the
paper's 200 ImageNet class names, 20 val photos each, one rendered word image per language, centered
cosine, rank-1 share among 50. Models: `dinov3_h` (image-only), `clip_b16` (vision tower only),
`untrained_vitb` (random floor). This ledger builds `SPEC.md` Part II **C** (around line 225) and **D2**
(around line 244–258).

## Commands

```bash
bash scripts/setup.sh                           # venv, fonts, ImageNet val parquet (700 MB), photos, tests
.venv/bin/python -m pytest -q tests             # unit tests (51 at ledger start); never run pytest on legacy/
.venv/bin/python -m scripts.run_core --from-cache   # Part I from cached embeddings
.venv/bin/python -m scripts.build_site          # rebuild site/index.html from results
# added by this ledger:
.venv/bin/python -m scripts.run_layers [--models dinov3_h clip_b16 untrained_vitb] [--from-cache]   # Z02
.venv/bin/python -m scripts.build_zeroshot_photos                                                   # Z05
.venv/bin/python -m scripts.build_zeroshot_labels                                                   # Z06
.venv/bin/python -m scripts.run_zeroshot [--models ...] [--from-cache]                              # Z08
```

Results go to `results/<user>/` where `<user>` = `src.config.results_user()` (git user.name, lower-cased;
the owner's is `ahmetsukrukilic`). Never hard-code that name; use `CORE_DIR`, `EMBEDDINGS_DIR`.

## Models in `src/embed.py`

| key | loader | blocks L | width D | class token today |
|---|---|---|---|---|
| `dinov3_h` | timm `vit_huge_plus_patch16_dinov3.lvd1689m` (an `Eva`, 4 register tokens after the class token) | 32 | 1280 | input of `self._model.norm` (forward hook :34), token 0 |
| `clip_b16` | `transformers.CLIPVisionModel` | 12 | 768 | `hidden_states[-1][:, 0]` (:58), before `post_layernorm` |
| `untrained_vitb` | `transformers.ViTModel` from a config, `torch.manual_seed(SEED)` | 12 | 768 | `hidden_states[-1][:, 0]`, before the final `layernorm` |

HF `hidden_states` has L+1 entries: index 0 is the embedding output (for CLIP, after `pre_layrnorm`),
index i the output of block i. timm Eva `forward_features` (`.venv/lib/python3*/site-packages/timm/models/eva.py`
:1141–1178) runs `for blk in self.blocks: x = blk(x, rope=...)` then `self.norm(x)`; so the output of
`blocks[-1]` equals the norm's input, i.e. today's embedding. A tiny DINOv3-shaped model for tests:
`timm.create_model("vit_small_patch16_dinov3", pretrained=False, img_size=224, depth=2)` (no download;
`kwargs` override `model_args`).

## Key code anchors

- `src/embed.py`
  - `pick_device` :12–17 — also imported by `src/vlm.py` :78 and `scripts/generate.py` :38,
    `scripts/nn_decode.py` :165. Do not change.
  - `Encoder.__init__` :21–48; timm pre-norm hook :34; `_forward` :50–59; `__call__` :61–65 (validates
    `(N,224,224,3)` uint8, batches by `BATCH_SIZE`); `load_encoder` :68–69.
  - Callers of `enc(...)`: `scripts/run_core.py` :124–126, `scripts/seed_check.py` :66–68,
    `scripts/nearest_photos.py` :38–39, `scripts/run_rendering.py` :131–132, `scripts/generate.py` :80–81.
- `src/config.py` — `CORE_DIR` :30, `EMBEDDINGS_DIR` :31, `CLASS_NAMES_PATH` :35, `N_CONCEPTS = 50` :36,
  `SAMPLE_SEED = 0` :37, `PHOTO_MANIFEST` :39, `DOWNLOAD_DIR` :40, `IMAGENET_REPO` :43,
  `IMAGENET_VAL_FILES` :44, `PHOTOS_PER_CONCEPT = 20` :45, `IMG_SIZE` :47, `LANG_NAMES` :53, `FONTS` :58,
  `FONT_SIZE` :62, `N_PERM` :64, `N_BOOT` :65, `SEED` :66, `BATCH_SIZE = 32` :67, `MODELS` :80.
- `src/concepts.py` — `load_class_names` :13 (200 rows sorted by `word`: `word, wnid, imagenet_index,
  category, class_name`), `sample_concepts` :20, `load_translations(lang)` :29 (Part I's 50 words only).
- `src/render.py` — `render_word` :13, `render_words(words, lang)` :32 (font and size per language).
- `src/compare.py` — `center` :8, `cross_cosine` :12 (**requires equal shapes**, :14 — C's 4,000 x 200
  matrices need their own cosine), `similarity` :21, `correct_ranks` :27 (ties count for the correct
  class), `topk_accuracy` :32, `bootstrap_ci` :45.
- `src/vlm.py` — `layer_rows(Q, C, n_perm, seed)` :49–70: Q, C `(n, layers, D)` → one dict per layer
  (`layer` 0-based, `n, top1, ci_low, ci_high, median_rank, gap, p`), centered as Part I, NaN when a set is
  constant. `N_PERM_LAYER = 1000` :30. Importing it is fine; **editing `src/vlm.py` is not** (qwen-lora Q10).
- `src/spelling.py` — `spelling_similarity(word, english)` :24.
- `scripts/run_core.py` — `LANGS` :36, `PAIRS` :38 (`<lang>_photo` x7, `<lang>_en` x6), `load_photos(manifest)`
  :42 (one `(20,224,224,3)` array per concept), photo mean per concept :125, metrics rows :133–142.
- `scripts/fetch_photos.py` — selection rule :34–43 (first 20 rows of the class, file order, class index
  checked against parquet label names :37), crop :51, **deletes every folder in `data/photos/`** :45–48,
  writes the shared manifest :69–77. Do not run it with other settings; do not edit it.
- `scripts/seed_check.py` — `read_photos(class_indices, per_class)` :29–46: first `per_class` rows per class
  straight from the parquet, center-cropped, nothing written to disk.
- `scripts/generate.py` — bridge photos: `TRAIN_PER_CLASS = 5` :42, `bridge_data` :68–89 with
  `train_classes` = all 1,000 minus the 50 Part I classes :75 (so 4,750 photos, including 150 paper classes:
  see ADR-ZL04). Do not edit (Uffe's diffusion decode).
- `scripts/build_site.py` — `vlm()` :44–60 (pattern for a CSV → JSON section), `main` :63–75 puts each
  section into `data[...]`, `/*DATA*/` marker. `site/template.html` — sections `genPanel` :196, `vlmPanel`
  :202 (hidden until data exists), `lineChart(title, series, y, ticks, dashed)` :398, `drawVlm` :417.

## Data facts

- `data/paper_class_names.tsv`: 200 rows, unique `word` (single English word), `imagenet_index` 0–999.
- `data/photos/manifest.json` (shared input, never edit): `concepts` (50), `photos` = `{word: [{"file",
  "row"}...20]}`, `crop`, `split_files`.
- Parquet: `.downloads/imagenet_val/data/validation-0000{0,1}-of-00002.parquet`, columns `image`
  (`{"bytes"}` 256x256 JPEG) and `label`; class names in the schema metadata
  (`json.loads(f.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]`). 50 rows per
  class.
- MUSE (via word-vectors E0, ADR-ZL08): one `source target` pair per line, whitespace-separated, a source
  can repeat with several targets. URL pattern
  `https://dl.fbaipublicfiles.com/arrival/dictionaries/{src}-{tgt}.txt`.
- Existing caches on the owner's Mac (`results/ahmetsukrukilic/embeddings/`, gitignored):
  `core_<model>.npz` (Part I final-block vectors), `bridge_dinov3_h.npz`.

## Files this ledger creates

`src/layers.py`, `scripts/run_layers.py`, `tests/test_layers.py`, `tests/test_embed.py` (Z01–Z02);
`src/zeroshot.py`, `tests/test_zeroshot.py` (Z04); `scripts/build_zeroshot_photos.py`,
`tests/test_build_zeroshot_photos.py`, `data/zeroshot/manifest.json` (Z05);
`scripts/build_zeroshot_labels.py`, `tests/test_build_zeroshot_labels.py`, `data/zeroshot/labels.tsv`
(Z06); `scripts/run_zeroshot.py` (Z08); results `layers.csv`, `layers_<model>.png`, `zeroshot.csv`,
`zeroshot_per_class.csv`, `zeroshot_labels.csv`.

## Conventions

- **Fixed before seen.** Every method detail is in `SPEC.md` (or an ADR here) before the run that produces
  its numbers. A change after seeing results is a new ADR, never a silent edit.
- **Tests on synthetic data** with a known answer, one test file per new module (`tests/test_compare.py`,
  `tests/test_vlm.py` show the style). Tests must not download models.
- **Data hygiene**: no `.venv`, `*.npz`, weights, `.env` or caches committed; results only under your own
  `results/<user>/`; any figure that shows photos goes to `results/*/core/nearest/`. The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7).
- **Shared inputs** need team agreement: `data/paper_class_names.tsv`, `data/photos/manifest.json`,
  `N_CONCEPTS`/`SAMPLE_SEED`.
- **Experiments** (`verify-experiment` skill) and **write-ups** (`verify-findings` skill): run the matching
  skill before calling a task done. Claims about meaning use word → photos, not word → English word; state
  n and chance; overlapping intervals = "cannot be told apart".
- **Git**: feature branch; merge into `main` only through a PR (README "Team rules"). Commit message
  `Z{NN}: <title>`. No AI attribution lines in commits or PRs (owner rule).
- Ledgers live in `.ledgers/<slug>/`. Style: plain short sentences; tables for numbers; no marketing words.
