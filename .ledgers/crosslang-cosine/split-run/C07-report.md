# C07 report, phase 1: bridge stage code (lane B)

Status: DONE_WITH_CONCERNS (phase 1 only; phase 2 waits for the Part I rerun after the raqm fix)

## Step 0

The first `git merge --no-edit crosslang-cosine` was refused. The untracked
`split-run/C01-report.md` in this worktree would have been overwritten, and the integration branch had
committed it. I checked it with `diff`: byte-identical. I moved my copy to the session scratchpad and
merged: fast-forward `3f64aba..cd8367a` (C02 `src/crosslang.py`, C11 code, ADR-XL13). Nothing was lost.

## Commit

- `91aeec5` C07: Image generator: bridge stage (code)
  - `scripts/run_crosslang_pictures.py` (new, 157 lines)
  - `.ledgers/crosslang-cosine/tasks/C07-image-generator-bridge.md`: Status `in_progress`; only "Write
    the script" ticked; Notes include the controller's phase-1 sentence.
  No outputs committed, no AI attribution lines, not pushed. No STATE, DECISIONS or run-ledger edits.

## The script

- `python -m scripts.run_crosslang_pictures --stage bridge`. Numpy only, about 4 s; loads no model.
  It imports `bridge_data`, `fit_bridge`, `to_decoder_space` (generate) and `load_core` (nn_decode).
  Importing them pulls in torch but not timm or diffusers.
- Missing `bridge_dinov3_h.npz`: exit 1 with a message, before `bridge_data` is ever called. Missing
  `core_dinov3_h.npz`: exit 1 with nn_decode's `run_core` hint. Both tested with a throwaway
  `RESULTS_USER`; nothing was written.
- Bridge: `fit_bridge(**bridge_data("dinov3_h", set(tested), device="cpu", force=False))`, with `tested` =
  the manifest's `imagenet_index` values. Directions exactly as `nn_decode.main`: word =
  `core[lang] - mean`, photo = `core["photo"] - b["mx"]`. Bridged = `to_decoder_space(direction, b)`.
- Scoring only through `src.crosslang`: `pair_rows(E, against=photo)`, `lookalike_rows(E, words)`
  (English words from the manifest, other languages from `load_translations`), `plot_heatmap`, and
  `COLUMNS` for the column order. Rows are tagged `output=picture, model=dinov3_h, route=pixels,
  readout=""`, `stage` in `dino`/`bridge`, `layer` empty.
- Saves `crosslang_bridge_dinov3_h.npz` (`words`, `bridge__{lang}`, `bridge__photo`; float32, (50, 768)).
- Built for C08: `--stage` currently has the one choice `bridge`. `STAGES = (dino, bridge, picture)` sets
  the path order in `score()`. C08 adds `--stage picture`, `--smoke` and a picture source that fills
  `stages["picture"]` when its npz exists. dino and bridge are recomputed on every run, so each run
  rewrites the CSVs and heatmaps from every stage whose input exists.

## Phase-1 verification (the task's Verification, run as written from the worktree root, on the pre-fix arrays)

```
74 passed in 11.20s
bridge: lambda 1.0, held-out cosine 0.6163
wrote .../results/k3ngi-b/embeddings/crosslang_bridge_dinov3_h.npz
   dino: mean top1 all 0.116, clean 0.092, Latin 0.390; vs photo en 0.70 es 0.42 fr 0.24 ru 0.30 ar 0.00 ja 0.02 zh 0.00
 bridge: mean top1 all 0.110, clean 0.098, Latin 0.353; vs photo en 0.66 es 0.38 fr 0.26 ru 0.24 ar 0.02 ja 0.00 zh 0.02
wrote crosslang_pictures.csv (98 rows), crosslang_pictures_lookalike.csv (16 rows), 2 heatmaps in .../results/k3ngi-b/core/crosslang
stage
bridge    0.110
dino      0.116
Name: top1, dtype: float64
```

These numbers come from arrays whose Arabic word images were rendered wrong. They prove the code runs.
They are not results, and they are not in Notes.

Extra checks, all passed:
- 2 x (42 + 7) = 98 rows; 7 `lang_b = photo` rows per stage. The `crosslang_embeddings.csv` cross-check
  was skipped because C03's file is not in this worktree yet.
- Two runs gave byte-identical CSVs (deterministic).
- Every `top1`, `gap` and `median_rank` in the 98 rows equals a direct `src.compare` recomputation
  (`similarity`, `correct_ranks`, `match_gap`) from the arrays. Max difference: 0.
- `|cos_same - cos_diff - gap|` <= 1.4e-8. On dino word rows, `cos_same == cos_same_raw` to 4e-8, as it
  should be, because the directions are already centered. No NaN.
- The saved `bridge__en` equals `to_decoder_space(core["en"] - mean, b)` exactly. `words` is in manifest
  order.
- Both heatmaps opened with Read: two 7x7 panels each, grey diagonal, readable labels.

Cleanup: deleted `crosslang_pictures.csv`, `crosslang_pictures_lookalike.csv`,
`crosslang/heatmap_picture_dinov3_h_pixels_{dino,bridge}.png` and the then-empty `results/k3ngi-b/core/`
folders from the worktree. Kept `results/k3ngi-b/embeddings/crosslang_bridge_dinov3_h.npz`
(gitignored); phase 2 overwrites it. `git status` was clean after the commit, apart from this report.

## Concerns

1. `results/k3ngi-b/embeddings` is a symlink to the main checkout, so the bridge npz now sits in the
   shared embeddings folder of the main checkout. This is expected (you asked to leave it there), but it
   is visible from every worktree.
2. Look-alike CSV layout: I chose the six tag columns `output, model, route, readout, stage, layer` (layer
   empty), then `lookalike_rows`' keys. Lane A's C03 may tag its `_lookalike.csv` differently. Worth
   aligning at merge so C09 and C10 can read both the same way.
3. The CSVs are written at full precision, with no `float_format`. Rounding to 4 decimals would break the
   C07 cross-check tolerance (`gap` within 1e-5).
4. The C07 Step "Open both heatmaps with Read; run the verify-experiment skill" is left unticked. The
   heatmaps were opened in phase 1, but the skill and the final outputs belong to phase 2.
5. ADR-XL13 (empty outputs never agree) does not touch C07. C08's labels are integers.

## Files

- `scripts/run_crosslang_pictures.py` (committed)
- `.ledgers/crosslang-cosine/tasks/C07-image-generator-bridge.md` (committed)
- `.ledgers/crosslang-cosine/split-run/C07-report.md` (this file, not committed)
