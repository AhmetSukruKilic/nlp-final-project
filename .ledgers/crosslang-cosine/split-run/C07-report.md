# C07 report: bridge stage (lane B)

Status: DONE (phase 2 complete; C07 is `done`). Two minor concerns, listed at the end.

# Phase 2 (2026-11-25)

## Steps 1 and 2: merge, then look-alike columns

- My local `C07-report.md` was identical to the copy committed on integration, so I deleted it and ran
  `git merge --no-edit crosslang-cosine`: fast-forward `91aeec5..9c76b2a`. It brought in C03's
  `run_crosslang_embed.py`, the Part I rerun outputs, ADR-XL14 and the C06 code.
- My look-alike rows already came out in C03's order. I still made the order explicit:
  `run_crosslang_pictures` now imports `LOOKALIKE_COLUMNS` from `scripts.run_crosslang_embed` and passes
  it as the DataFrame's `columns`. It raises an error if the row keys ever differ, so no column can be
  dropped silently.

## Commits (phase 2)

- `85fb9fa` C07: look-alike columns as C03 (script only, +6/-2)
- `aa7a0ca` C07: Image generator: bridge stage (no drawing)
  - `results/k3ngi-b/core/crosslang_pictures.csv` (98 rows)
  - `results/k3ngi-b/core/crosslang_pictures_lookalike.csv` (16 rows)
  - `results/k3ngi-b/core/crosslang/heatmap_picture_dinov3_h_pixels_{dino,bridge}.png`
  - the task file: every step ticked, Status `done`, phase-2 Notes with numbers.

No npz staged (`crosslang_bridge_dinov3_h.npz` stays in the gitignored, symlinked `embeddings/`). No AI
attribution lines, not pushed. No STATE, DECISIONS, run-ledger or other-ledger edits. C08 not started.

## Verification (the task's command, run as written from the worktree root, on the fixed arrays)

```
75 passed in 5.20s
bridge: lambda 1.0, held-out cosine 0.6163
wrote .../results/k3ngi-b/embeddings/crosslang_bridge_dinov3_h.npz
   dino: mean top1 all 0.119, clean 0.097, Latin 0.383; vs photo en 0.70 es 0.42 fr 0.24 ru 0.30 ar 0.00 ja 0.02 zh 0.00
 bridge: mean top1 all 0.117, clean 0.108, Latin 0.360; vs photo en 0.66 es 0.38 fr 0.26 ru 0.26 ar 0.08 ja 0.00 zh 0.02
wrote crosslang_pictures.csv (98 rows), crosslang_pictures_lookalike.csv (16 rows), 2 heatmaps in .../results/k3ngi-b/core/crosslang
stage
bridge    0.117
dino      0.119
Name: top1, dtype: float64
```

The cross-check against `crosslang_embeddings.csv` was skipped because C03's CSV is not in this
worktree. Please run it on integration after both lanes merge.

## verify-experiment: PASS

1. Tests: 75 passed.
2. Real run: `python -m scripts.run_crosslang_pictures --stage bridge`, about 4 s; output above.
3. Outputs: both CSVs, both heatmaps and the npz are where the docstring says. Both heatmaps opened with
   Read: two 7x7 panels, labels readable, grey diagonal, colour bars match the panel titles.
4. Agreement with known numbers: our `dino` rows match `metrics.csv` (dinov3_h, centered). That is 13
   rows: the 6 `{lang}_en` and the 7 `{lang}_photo`. They agree on top1, ci_low, ci_high, median_rank,
   gap and match_cos (= `cos_same`) to 4.7e-5, which is the 4-decimal rounding of `metrics.csv`.
   Separately, all 98 rows equal a direct `src.compare` recomputation from the arrays (max difference 0).
5. Determinism: two runs gave byte-identical CSVs (both files).
6. Docstring: it states the command, the outputs and the gitignored npz.

Other checks:
- `|cos_same - cos_diff - gap|` <= 1.4e-8; no NaN.
- The look-alike columns equal C03's `LOOKALIKE_COLUMNS`. Group sizes are 13/37, 15/35, 20/30 and 11/39,
  as in ADR-XL03.
- The saved `bridge__ar` equals `to_decoder_space(core["ar"] - mean, b)` exactly, and `words` is in
  manifest order.

## Numbers (also in the task's Notes)

Bridge: lambda 1.0, held-out cosine 0.6163.

Mean top1 per pair group (chance 0.02; mean centered gap in brackets):

| stage | all (42 rows) | clean (8) | Latin (6) |
|---|---|---|---|
| dino | 0.119 (0.087) | 0.097 (0.062) | 0.383 (0.303) |
| bridge | 0.117 (0.100) | 0.108 (0.074) | 0.360 (0.332) |

`lang_b = photo` top1 per language (`dino` equals Part I's `{lang}_photo` centered):

| stage | en | es | fr | ru | ar | ja | zh |
|---|---|---|---|---|---|---|---|
| dino | 0.70 | 0.42 | 0.24 | 0.30 | 0.00 | 0.02 | 0.00 |
| bridge | 0.66 | 0.38 | 0.26 | 0.26 | 0.08 | 0.00 | 0.02 |

What this shows: the bridge keeps cross-language agreement about where it was. top1 changes by at most
0.023 in any group, and the centered gap rises a little in all three. Most of the Latin agreement sits in
look-alike concepts at both stages. For es-fr, top1 A→B / B→A is 0.75/0.85 for look-alike concepts
against 0.13/0.10 for the rest at `dino`, and 0.70/0.80 against 0.17/0.10 at `bridge`.

## Concerns (phase 2)

1. The cross-check against `crosslang_embeddings.csv` has not run anywhere yet. C03's CSV is written at
   `%.8f` and ours at full precision. That fits the check's tolerances (top1 within 1e-9, since top1 is a
   multiple of 0.02 and exact either way; gap within 1e-5), so I expect it to pass on integration.
2. `scripts.run_crosslang_pictures` now imports from `scripts.run_crosslang_embed` (lane A's file) to get
   the one column tuple. If C04 or C05 rename `LOOKALIKE_COLUMNS`, this import breaks loudly. That is
   intended, but worth knowing.

# Phase 1 (kept for the record)

- Step 0: my untracked `C01-report.md` was identical to the integration copy, so I moved it to the
  scratchpad and merged `3f64aba..cd8367a`.
- `91aeec5` C07: Image generator: bridge stage (code). Script only; task file Status `in_progress`.
- The script: numpy only, loads no model. A missing bridge cache or a missing core npz gives exit 1 and
  writes nothing (both tested). Directions are exactly those of `nn_decode.main`, and scoring goes only
  through `src.crosslang`. It saves `crosslang_bridge_dinov3_h.npz` (`words`, `bridge__{lang}`,
  `bridge__photo`). For C08, `STAGES = (dino, bridge, picture)` already fixes the path order; C08 adds
  `--stage picture`, `--smoke` and a picture source.
- Phase-1 verification on the pre-fix arrays passed (74 tests, 98 rows, deterministic, equal to a direct
  recomputation). Those outputs were deleted, not committed; their numbers were never recorded as results.

## Files

- `scripts/run_crosslang_pictures.py` (committed)
- `results/k3ngi-b/core/crosslang_pictures.csv`, `crosslang_pictures_lookalike.csv`,
  `crosslang/heatmap_picture_dinov3_h_pixels_{dino,bridge}.png` (committed)
- `.ledgers/crosslang-cosine/tasks/C07-image-generator-bridge.md` (committed)
- `results/k3ngi-b/embeddings/crosslang_bridge_dinov3_h.npz` (gitignored)
- `.ledgers/crosslang-cosine/split-run/C07-report.md` (this file; updated, not committed)
