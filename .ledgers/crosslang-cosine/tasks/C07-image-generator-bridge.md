# C07 — Image generator: bridge stage (no drawing)
REPO: this · Depends: C01, C02 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

The "embedding → picture" generator is DINOv3-H word embedding minus its language mean → ridge bridge
into CLIP ViT-L/14 image space → Stable unCLIP. This task measures the vector the decoder is handed,
before any drawing: does the bridge keep the seven language versions of a concept together, or pull
them apart? Pure numpy on the existing bridge cache; seconds. C08 draws and re-encodes the pictures.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does the bridge keep chien and собака together?" | Unknown; only the 8-concept pilot pictures exist | `crosslang_pictures.csv` rows `stage=bridge`, all 42 ordered pairs |
| The starting point of the picture path | Part I DINOv3-H rows | `stage=dino` rows (the same centered directions), equal to C03's `dinov3_h` rows when C03 has run |
| Word decode inputs against photo decode inputs | Not compared | rows `lang_b = photo` at `dino` and `bridge`: each language's bridged word vs the bridged photo mean |
| Bridge quality | Printed by `generate.py` (held-out cosine 0.6163 in the pilot) | Same number printed and written into Notes |

**Unchanged on purpose:** `scripts/generate.py`, `scripts/nn_decode.py`, `bridge_dinov3_h.npz`,
`core_dinov3_h.npz`, every generated picture and pilot CSV.

## Non-negotiables
- If `EMBEDDINGS_DIR / "bridge_dinov3_h.npz"` is missing, exit 1 with a message. Never call
  `bridge_data` without its cache (it downloads the decoder and ImageNet photos).
- Bridge: `fit_bridge(**bridge_data("dinov3_h", set(tested), device="cpu", force=False))` where `tested` =
  the manifest's `imagenet_index` values; with the cache present no model is loaded.
- Directions exactly as `nn_decode.main` :182-184: word = `core[lang] - core[lang].mean(axis=0)`;
  photo = `core["photo"] - b["mx"]`. Bridged = `to_decoder_space(direction, b)` (768-d).
- Rows: `output=picture, model=dinov3_h, route=pixels, readout=""`, `stage ∈ {dino, bridge}`, `layer`
  empty; `pair_rows(E, against=photo)` for the `lang_b = photo` rows.
- Save `EMBEDDINGS_DIR / "crosslang_bridge_dinov3_h.npz"` (`words`, `bridge__{lang}`, `bridge__photo`);
  C08 reads it to draw exactly these vectors.

## Context (anchors)
- `scripts/generate.py` — `bridge_data` :68 (cache path :70), `fit_bridge` :91 (returns `W, mx, my, sx,
  lambda, heldout_cosine, y_centered_norm`), `to_decoder_space` :114.
- `scripts/nn_decode.py` — `load_core` :45, directions :182-184.
- `src/crosslang.py` (C02) — `pair_rows`, `lookalike_rows`, `plot_heatmap`.

## Files touched
- `scripts/run_crosslang_pictures.py` — create (docstring; `--stage bridge` here, `--stage picture` added by C08)
- `results/<user>/core/crosslang_pictures.csv` — create
- `results/<user>/core/crosslang_pictures_lookalike.csv` — create
- `results/<user>/core/crosslang/heatmap_picture_dinov3_h_pixels_{dino,bridge}.png` — create
- `results/<user>/embeddings/crosslang_bridge_dinov3_h.npz` — create (gitignored)

## Steps
- [x] Write the script (`--stage bridge`); it rewrites the CSV from every stage whose input exists.
- [x] Run it; record lambda and held-out cosine.
- [x] Open both heatmaps with Read; run the `verify-experiment` skill.
- [x] Notes: mean top1 per group at `dino` and `bridge`, and the `lang_b = photo` top1 per language.

## Definition of done
- 2 stages × (42 + 7) = 98 rows; `dino` rows equal `crosslang_embeddings.csv` `dinov3_h` `final` rows if that file exists.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_crosslang_pictures --stage bridge && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
p = pd.read_csv(CORE_DIR / "crosslang_pictures.csv")
b = p[p.stage.isin(["dino", "bridge"])]
assert len(b) == 2 * (42 + 7), len(b)
assert set(b[b.lang_b == "photo"].lang_a) == {"en", "es", "fr", "ru", "ar", "ja", "zh"}
f = CORE_DIR / "crosslang_embeddings.csv"
if f.exists():
    e = pd.read_csv(f)
    e = e[(e.model == "dinov3_h") & (e.stage == "final")]
    m = b[b.stage == "dino"].merge(e, on=["lang_a", "lang_b"], suffixes=("", "_e"))
    assert len(m) == 42 and (m.top1 - m.top1_e).abs().max() < 1e-9 and (m.gap - m.gap_e).abs().max() < 1e-5
print(b[b.lang_b != "photo"].groupby("stage").top1.mean().round(3))
EOF
```

Expected: tests pass; the bridge line (lambda, held-out cosine 0.616); mean rank-1 for `dino` and `bridge`.

## Notes
- Phase 1: code verified on pre-fix Part I arrays; lambda 1.0, held-out cosine 0.6163; outputs to be
  regenerated after the Part I rerun.
- Phase 1 (2026-11-25, lane B, after merging `crosslang-cosine` at `cd8367a`). `core_dinov3_h.npz` on this
  Mac was made with Pillow without raqm, so its Arabic word images are wrong. Phase 1 therefore only proves
  the code: the task's Verification passed (74 tests; 98 rows; 7 photo rows; the `crosslang_embeddings.csv`
  cross-check skipped because C03's file is not in this worktree yet). Two runs gave byte-identical CSVs.
  Every `top1`, `gap` and `median_rank` (98 rows) equals a direct `src.compare` recomputation from the
  arrays exactly. Both heatmaps opened and render. Missing bridge cache or missing core npz: exit 1,
  nothing written. The CSVs and heatmaps were deleted, not committed. `crosslang_bridge_dinov3_h.npz` was
  left in place; phase 2 overwrites it. No numbers recorded here: they come from the post-fix arrays in
  phase 2.
- Design for C08: `--stage` has the choice `bridge` only. C08 adds `picture` (and `--smoke`) and a source
  that adds `stages["picture"]` when its npz exists; `score()` already walks `STAGES = (dino, bridge,
  picture)` in path order. dino and bridge are always recomputed from `core_dinov3_h.npz` and the bridge
  cache (numpy, seconds), so every run rewrites the CSVs from all stages whose input exists.
- `crosslang_pictures_lookalike.csv` columns: `output, model, route, readout, stage, layer` (layer empty)
  then `lookalike_rows`' `lang_a, lang_b, group, n, top1_ab, top1_ba, cos_same`. The CSVs are written at
  full precision, because the C07 cross-check needs `top1` within 1e-9 and `gap` within 1e-5.
- **Phase 2 (2026-11-25, after merging `crosslang-cosine` at `9c76b2a`):** the Part I arrays were
  regenerated with raqm (fribidi), and Kenji's rerun matches Ahmet's `metrics.csv` on all 78 rows. The
  look-alike CSV now uses C03's `LOOKALIKE_COLUMNS`, imported from `scripts.run_crosslang_embed`
  (commit "C07: look-alike columns as C03").
- **Bridge:** lambda 1.0, held-out cosine 0.6163, the same as the pilot.
- **Verification** (run as written): 75 passed. 98 rows; 7 photo rows per stage. The cross-check against
  `crosslang_embeddings.csv` was skipped because C03's CSV is not in this worktree; the controller runs it
  on integration.
- **verify-experiment: PASS.**
  - Tests pass.
  - Real run: 4 s.
  - Both CSVs, both heatmaps and the npz exist where the docstring says.
  - Both heatmaps opened: labels readable, grey diagonal.
  - Agreement with `metrics.csv` (dinov3_h, centered): the 6 `{lang}_en` and 7 `{lang}_photo` rows match
    our `dino` rows on top1, ci_low, ci_high, median_rank, gap and match_cos (= cos_same) to 4.7e-5,
    which is the 4-decimal rounding of `metrics.csv`.
  - All 98 rows equal a direct `src.compare` recomputation (max difference 0).
  - Two runs gave byte-identical CSVs.
  - The docstring states the command, the outputs and the gitignored npz.
- **Mean top1 per pair group** (chance 0.02; in brackets: mean centered gap):

  | stage | all (42 rows) | clean (8) | Latin (6) |
  |---|---|---|---|
  | dino | 0.119 (0.087) | 0.097 (0.062) | 0.383 (0.303) |
  | bridge | 0.117 (0.100) | 0.108 (0.074) | 0.360 (0.332) |

  The bridge keeps cross-language agreement about where it was. top1 moves by at most 0.023 in a
  group; the centered gap rises a little in every group.
- **`lang_b = photo` top1 per language** (words of A against the photo directions):

  | stage | en | es | fr | ru | ar | ja | zh |
  |---|---|---|---|---|---|---|---|
  | dino | 0.70 | 0.42 | 0.24 | 0.30 | 0.00 | 0.02 | 0.00 |
  | bridge | 0.66 | 0.38 | 0.26 | 0.26 | 0.08 | 0.00 | 0.02 |

  `dino` equals Part I's `{lang}_photo` centered rank-1 share.
- **Look-alike** (top1 A→B / B→A):
  - dino: es-fr 0.75/0.85 look-alike vs 0.13/0.10 not; ja-zh 0.09/0.45 vs 0.03/0.05.
  - bridge: es-fr 0.70/0.80 vs 0.17/0.10; ja-zh 0.09/0.45 vs 0.00/0.08.
  Most of the Latin agreement sits in the look-alike concepts at both stages.
