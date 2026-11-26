# C12 — Qwen bridge: draw pictures from Qwen's hidden states
REPO: this · Depends: C08, C11 · Status: done
Read first: STATE.md, REFERENCE.md, ADR-XL17, then this.

## Goal
Owner's ask:

> if i want to fine tune a difusion model is it also possible? just like embed -> text can i do embed -> image with current results
> isnt qwen lm so embed->text
> ok write the C12 ledger task for qwen bridge
> and implement with subagents and run the process then investigate the result i am gonna sleep now gonna check the results tmw you go ahead

C08 draws from DINOv3-H vectors; C06 decodes Qwen vectors to text. C09 found the encoders differ (clean pairs:
DINOv3-H 0.10, Qwen LM 0.52), so the comparison mixes encoder and generator. C12 feeds **the same Qwen vector**
(LM layer 36, last token, the input of Qwen's own output head) to unCLIP through a ridge bridge, so one vector
goes to two decoders. Inference only except the ridge map (ADR-XL17).

## Before / After

| | Today | After this task |
|---|---|---|
| "Does unCLIP draw the same thing for 狗 and dog when given Qwen's vector?" | Only DINOv3-H vectors drawn (C08) | `crosslang_qwen_pictures.csv` stages `LM`, `bridge`, `picture` for 42 ordered pairs + 7 photo rows |
| "Same classifier label across languages?" | C08: clean pairs 0.05 vs chance 0.034 | `crosslang_qwen_label_agreement.csv` (21 rows) |
| Ceiling: is the Qwen bridge usable at all? | Unknown | photo-state pictures labelled right (share), and held-out bridge cosine printed and in Notes |
| Encoder vs generator | Confounded (C09) | Same layer-36 vector: text agreement (C04/C06) beside picture agreement (C12) |

**Unchanged on purpose:** every C07/C08 file and its picture cache, `crosslang_flow.csv`/`.png`,
`scripts/run_crosslang_pictures.py`, `scripts/run_crosslang_compare.py`, `scripts/generate.py`,
`scripts/nn_decode.py`, `src/qwen_states.py`, `src/vlm.py`, `bridge_dinov3_h.npz`.

## Non-negotiables
- Fit only on the 4,750 photos of the 950 untested classes: `scripts.seed_check.read_photos(untested, 5)` with
  `untested = [i for i in range(1000) if i not in tested]` — the exact call and order of `generate.bridge_data`
  :68-88, so row k of the new Qwen states matches row k of `bridge_dinov3_h.npz["y"]`. Check it: re-encode the
  first 8 photos with `decoder_embed` and require cosine > 0.999 with `y[:8]`; otherwise stop.
- Never fit on word images or the 50 tested classes. No other training (no LoRA, MLP, adapter, diffusion).
- Machine lock: the photo-state run (Qwen, ~20-30 min) and the drawing run (unCLIP, ~1 h) run one after the
  other, never together, never beside another Qwen/unCLIP job. Long runs in the background.
- New script only; import C07/C08 helpers from `scripts/run_crosslang_pictures.py`, do not edit it.
- Separate picture cache `CORE_DIR/generated/qwen25_vl_3b/nn_decode/<cond>/<word>.png`.
- Commit CSVs, heatmap, contact sheet. Never stage PNGs or npz (ADR-XL16).
- Every result file under `results/k3ngi-b/` (`RESULTS_USER=k3ngi-b`, owner decision 2026-11-26).

## Context (anchors)
- `scripts/generate.py` — `bridge_data` :68 (photo order, cache `bridge_{key}.npz` with `x`, `y`), `fit_bridge`
  :91 (ridge, returns `W, mx, my, sx, lambda, heldout_cosine, y_centered_norm`), `to_decoder_space` :114,
  `load_decoder` :47, `decoder_embed` :59, `contact_sheet` :146.
- `scripts/seed_check.py` — `read_photos` :29.
- `scripts/nn_decode.py` — `picture_path` :75, `draw_missing(todo, root, args, bridge, device)` :79 (uses
  `to_decoder_space` with the bridge dict it is given), `label_pictures` :98.
- `src/qwen_states.py` — `lm_states(vlm, images, slots)` :101 → `{"last","mean"}: (N, 37, 2048)`.
- `src/vlm.py` — `VLM` :74, `FILLER = "."` :27.
- `scripts/run_crosslang_pictures.py` — `concepts` :82, `language_words` :89, `score` :118, `encode` :151,
  `picture_stage` :163 (the C08 pattern to copy), `DRAW_ARGS` :73, `CONDS` :71.
- `src/crosslang.py` — `pair_rows`, `agreement_rows`, `lookalike_rows`, `plot_heatmap`, `COLUMNS`, `CLEAN_PAIRS`.
- Inputs: `EMBEDDINGS_DIR/qwen_states_qwen25_vl_3b.npz` (C11: `last__pixels_{lang}`, `last__photo`, (50,37,2048)),
  `EMBEDDINGS_DIR/bridge_dinov3_h.npz` (`y`), C04 rows in `crosslang_embeddings.csv` (model `qwen25_vl_3b`,
  stage `LM`, route `pixels`, readout `last`, layer 36).

## Files touched
- `scripts/run_crosslang_qwen_pictures.py` — create (`--stage photos|bridge|picture`, `--smoke`)
- `tests/test_crosslang_qwen_pictures.py` — create
- `results/<user>/embeddings/qwen_bridge_photos_qwen25_vl_3b.npz` — create (gitignored; `x35`, `x36` (4750, 2048))
- `results/<user>/core/crosslang_qwen_pictures.csv`, `crosslang_qwen_pictures_lookalike.csv` — create
- `results/<user>/core/crosslang_qwen_picture_labels.csv`, `crosslang_qwen_label_agreement.csv` — create
- `results/<user>/core/crosslang/heatmap_picture_qwen25_vl_3b_pixels_picture_L36.png` — create
- `results/<user>/core/crosslang_qwen_pictures.jpg` — create (contact sheet)
- `results/<user>/core/generated/qwen25_vl_3b/nn_decode/**.png` — create (~400, not staged)
- `results/<user>/embeddings/crosslang_qwen_pictures_qwen25_vl_3b.npz` — create (gitignored; bridge vectors and re-encodings)
- `.ledgers/crosslang-cosine/STATE.md`, this file — Notes

## Steps
- [x] Script `--stage photos`: load Qwen, `read_photos(untested, 5)` in `bridge_data`'s order, `lm_states` with
      `[FILLER] * n`, keep `last[:, 35]` and `last[:, 36]`, save the npz; alignment check against `y[:8]`
      (needs the decoder; run it after Qwen is freed). `--smoke`: 16 photos, prints shapes, writes nothing.
- [x] `--stage bridge`: fit `fit_bridge(x36, y)` (also report layer 35's held-out cosine), build directions
      (word: `last__pixels_{lang}[:,36]` minus language mean; photo: `last__photo[:,36] - b["mx"]`), score
      stages `LM` and `bridge`; check `LM` rows equal C04's layer-36 rows (top1 diff 0).
- [x] `--stage picture`: `draw_missing` into the Qwen cache, re-encode, label, score `picture`, agreement,
      look-alike, heatmap, contact sheet. `--smoke`: 3 concepts × photo + en, writes no CSV.
- [x] Tests: direction centering (mean zero per language), photo ceiling uses `mx`, row tags
      (model/readout/layer/stage), untested-class list excludes every tested index, `LM` stage equals a direct
      `pair_rows` call.
- [x] Run photos → bridge → picture smoke → picture full (background, serial). Note wall times.
- [x] Open the heatmap and contact sheet; run `verify-experiment`.
- [x] Notes: held-out cosine (L35, L36) vs DINOv3's 0.616; photo-ceiling labels correct vs C08's 0.78; per group
      top1 at `LM`, `bridge`, `picture` beside C08's `dino`, `bridge`, `picture`; label agreement vs chance beside
      C08 and C06 reply agreement; whether Arabic/Japanese/Mandarin pictures now show objects.

## Definition of done
- 400 PNGs in the Qwen cache; `crosslang_qwen_pictures.csv` has 3 × (42 + 7) rows; 21 label-agreement rows;
  400 label rows; contact sheet and heatmap exist.
- `LM` rows equal C04's layer-36 `pixels`/`last` rows; C07/C08 files byte-for-byte unchanged.
- No PNG and no npz staged.

## Verification
```bash
export RESULTS_USER=k3ngi-b
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
root = CORE_DIR / "generated" / "qwen25_vl_3b" / "nn_decode"
n_png = sum(1 for c in ("photo", "en", "es", "fr", "ru", "ar", "ja", "zh") for _ in (root / c).glob("*.png"))
assert n_png >= 400, n_png
q = pd.read_csv(CORE_DIR / "crosslang_qwen_pictures.csv")
assert len(q) == 3 * (42 + 7) and set(q.stage) == {"LM", "bridge", "picture"}, (len(q), set(q.stage))
e = pd.read_csv(CORE_DIR / "crosslang_embeddings.csv")
c04 = e[(e.model == "qwen25_vl_3b") & (e.stage == "LM") & (e.route == "pixels") & (e.readout == "last") & (e.layer == 36)]
lm = q[(q.stage == "LM") & (q.lang_b != "photo")]
m = lm.merge(c04, on=["lang_a", "lang_b"], suffixes=("", "_c04"))
assert len(m) == 42 and (m.top1 - m.top1_c04).abs().max() < 1e-9
assert len(pd.read_csv(CORE_DIR / "crosslang_qwen_picture_labels.csv")) == 400
a = pd.read_csv(CORE_DIR / "crosslang_qwen_label_agreement.csv"); assert len(a) == 21
assert (CORE_DIR / "crosslang_qwen_pictures.jpg").exists()
print(q[q.lang_b != "photo"].groupby("stage").top1.mean().round(3))
EOF
git diff --quiet HEAD -- results/k3ngi-b/core/crosslang_pictures.csv results/k3ngi-b/core/crosslang_flow.csv && echo "C08/C09 files unchanged"
git status --porcelain | grep -E 'generated/.*\.png$|\.npz$' | grep -v '^??' && echo "STAGED PNG/NPZ: unstage them" || echo "no PNG or npz staged"
```

Expected: tests pass; 400 PNGs; LM rows equal C04; mean top1 for `LM`, `bridge`, `picture`; "C08/C09 files
unchanged"; "no PNG or npz staged".

## Notes
- 2026-11-26, Ahmet's Mac, `RESULTS_USER=k3ngi-b`. Script and tests written by a subagent (87 tests pass), reviewed
  before the long runs. Photos smoke: 16 photos, alignment with `bridge_dinov3_h.npz` y[:8] cosine 1.00000.
- Photos stage: 4,750 photos, 3.2 h (2.4 s each; the smoke ran at 0.47 s). The Mac slept repeatedly (power log
  "Maintenance Sleep"); the picture run was then wrapped in `caffeinate -i`, which still did not stop every sleep.
  Wall times here are not compute times. Alignment again 1.00000.
- Bridge: layer 36 lambda 0.1, held-out cosine 0.6579; layer 35 lambda 1.0, 0.6565 (DINOv3-H bridge: 0.616).
  Lambda 0.1 is the smallest value of `RIDGE_LAMBDAS`, so the optimum may lie below the grid (not changed: the
  grid is `generate.py`'s, fixed before). `LM` rows vs C04 layer-36 rows: 42 matched, max |top1 diff| 0.
- Picture run: 400 needed, 6 reused (smoke), 394 drawn in 9335 s (sleep included; about 5 s per picture awake).
  Rerun on the cached pictures: all four `crosslang_qwen_*` CSVs byte-identical.
- Mean top1 over the 42 word pairs (in brackets the mean of the rows' 95% intervals, not an interval of the mean):

  | stage | all | clean | Latin |
  |---|---|---|---|
  | C12 `LM` (Qwen L36) | 0.348 | 0.515 [0.40-0.64] | 0.527 |
  | C12 `bridge` | 0.363 | 0.518 [0.39-0.65] | 0.560 |
  | C12 `picture` | 0.132 | 0.193 [0.10-0.31] | 0.193 [0.09-0.30] |
  | C08 `dino` | 0.119 | 0.097 [0.04-0.16] | 0.383 |
  | C08 `bridge` | 0.117 | 0.108 [0.04-0.18] | 0.360 |
  | C08 `picture` | 0.071 | 0.072 [0.03-0.13] | 0.227 [0.12-0.34] |

- The bridge keeps Qwen's agreement (clean 0.515 to 0.518). Drawing loses most of it: clean 0.518 to 0.193, and
  the average row intervals do not overlap (0.39-0.65 vs 0.10-0.31). Still, the clean-pair pictures agree more
  than C08's (0.193 vs 0.072; average intervals overlap slightly, 0.10-0.31 vs 0.03-0.13). Latin pairs are about
  the same as C08 (0.193 vs 0.227), and the look-alike split shows less spelling: en-fr look-alike 0.47/0.53,
  not 0.14/0.09 (C08 picture: 0.40/0.40 and 0.09/0.09).
- Photo ceiling: labels right 0.84 (C08 0.78). Word picture vs photo picture, top1: en 0.46, zh 0.42, fr 0.22,
  ru 0.18, es 0.16, ja 0.12, ar 0.08 (bridge stage: en 0.92, zh 0.84, fr 0.72, es 0.54, ru 0.52, ja 0.48, ar 0.20).
- Labels right per condition (C12 vs C08): photo 0.84/0.78, en 0.50/0.40, zh 0.36/0.02, fr 0.20/0.18,
  ru 0.14/0.16, es 0.12/0.28, ar 0.10/0.04, ja 0.06/0.02. Mandarin pictures now show objects (backpack, castle,
  bathtub, accordion on the contact sheet); Japanese stays mostly textures; Spanish got worse.
- Label agreement: clean pairs 0.14 vs chance 0.034 (C08 0.05), 9 of 21 pairs p < 0.05 (C08 6). en-zh 0.30
  [0.18-0.42], p 0.001 (C08 0.00); en-ar 0.14, p 0.003; en-ja 0.08, p 0.11; en-ru 0.04, p 0.44.
  Against text from the same model and layer: reply agreement (C06) clean 0.33 vs chance 0.007. C06's vector is
  layer 36 after the question prompt; C12's is layer 36 under the Part V template, so same model and layer, not
  the identical vector.
- Answer: both encoder and generator matter. With Qwen's vector, Mandarin and Arabic pictures carry the concept
  in a way DINOv3's never did, so C08's grey grids were mostly the encoder. But unCLIP (with a linear bridge)
  keeps only about a third of the agreement Qwen's vector has, while Qwen's own text head keeps it. Not
  separated here: unCLIP itself vs the linear bridge vs the word-image/photo gap (the bridge is fitted on photo
  states; photo pictures are labelled right 0.84, so the bridge+decoder work for photos).
- verify-experiment: PASS (tests; real run; outputs and figures opened; `LM` = C04 exactly; rerun identical;
  docstring lists commands and gitignored outputs). Verification command passed: 87 tests, "C08/C09 files
  unchanged", "no PNG or npz staged".
- Not committed (ADR-XL16): 400 PNGs under `results/k3ngi-b/core/generated/qwen25_vl_3b/nn_decode/`;
  `qwen_bridge_photos_qwen25_vl_3b.npz`, `crosslang_qwen_pictures_qwen25_vl_3b.npz` (gitignored).
