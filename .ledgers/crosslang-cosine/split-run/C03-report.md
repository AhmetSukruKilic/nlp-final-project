# C03 report — lane A (`crosslang-cosine-a`), phase 1

Status: DONE (phase 1: code only; outputs not committed, waiting for the Part I rerun with fribidi/raqm).

## Commits on `crosslang-cosine-a` (after `git merge --no-edit crosslang-cosine`, fast-forward to ab0d26d)

- `df66eea C02: empty output never agrees (ADR-XL13)`: `agreement_rows` and its docstring, new test
  `test_agreement_empty_output_never_agrees`, one Notes line in the C02 task file.
- `45144f3 C03: run_crosslang_embed script, phase 1 (code only, outputs pending Part I rerun)`:
  `scripts/run_crosslang_embed.py` and the C03 task file (first step ticked, Status `in_progress`,
  phase-1 Notes).

Before the merge: the controller had committed my C02 report, which collided with my untracked copy. The
two files were byte-identical, so I removed mine and merged.

## Step 1: ADR-XL13

An empty output never agrees, not even with another empty one, in `same` and in every shuffle behind
`chance_same` and `p`. It is coded as -1 on the A side and -2 on the B side, so it matches nothing. `n` stays
the number of concepts, and integer labels (0 included) are answers. **One addition beyond the ADR text:**
a float NaN also counts as empty, besides `""` and `None`. That is what pandas gives for an empty CSV cell
if C06/C09 read replies back from `crosslang_replies.csv`. Without it, NaN == NaN would depend on object
identity in the code lookup. It cannot change a number on the planned inputs: C06 passes `normalize_reply`
strings and C08 integers. The test checks:
- empty outputs on both sides (`""`, `None`, NaN) do not count as same;
- the row equals the one where those outputs are replaced by distinct non-matching strings, so the shuffles
  match too;
- integer labels with 0 still agree.

`pytest -q tests`: 69 passed.

## Step 2: C03 phase 1

`scripts/run_crosslang_embed.py`:
- `Unit` dataclass: tags `model, route, stage, readout`, and either `E` (for `pair_rows`) or `Q`, `C`
  (for `pair_rows_cross`). `score(unit)` tags the rows with `output="embedding"`.
- `SOURCES = {"partI": load_part_i}`. A loader takes the manifest words and returns Units, or raises
  `MissingInput(message with the command)`. `load_part_i` reads `core_{dinov3_h,clip_b16,untrained_vitb}.npz`,
  checks `words` against the manifest (raises otherwise), and returns 3 units: route `pixels`, stage
  `final`, readout `""`, no layers.
- `--sources` narrows. With no `--sources`, every source runs. `partI` is in `REQUIRED`: a missing npz
  calls `sys.exit` (exit 1) with `python -m scripts.run_core --models <model>`; checked with `RESULTS_USER`
  pointed at an empty folder, no folder was created. Any other source is skipped with a message when its
  input is missing, unless named in `--sources`, which exits 1. Each run rewrites both CSVs from exactly
  the sources it ran, so a narrowed run leaves out the rows of the sources it did not run.
- The generic loop scores every unit and adds look-alike rows for units with `E`. For every unit without
  layers it draws `crosslang/heatmap_embedding_<model>_<route>_<stage>.png`. Layered units (C04) get no
  generic heatmap: C04 adds its layer-36 and best-layer heatmaps and `qwen_lm_layers.png`. C05's three
  stage units get their heatmaps from the generic loop with the names its task expects.
- CSVs: `crosslang_embeddings.csv` (columns `COLUMNS`) and `crosslang_embeddings_lookalike.csv` (`output,
  model, route, readout, stage, layer, lang_a, lang_b, group, n, top1_ab, top1_ba, cos_same`). Floats are
  written to 8 decimals: the verification's 1e-6 gap identity would fail with run_core's `%.4f`.
- It prints a summary: mean top1 and mean gap per output, for the all/clean/Latin groups (ADR-XL10). For
  C04 this prints one line per layer; C04 may want to shorten it.

## Verification (phase 1), command run exactly as written from the worktree root

- `pytest -q tests`: 69 passed.
- `run_crosslang_embed`: 3 × 42 = 126 rows and 24 look-alike rows in about 1 s.
- Every assert passes: columns in `COLUMNS` order; 126 `final` rows; `cos_same - cos_diff == gap` to 1e-6;
  the 18 lang→en rows match `results/k3ngi-b/core/metrics.csv` to 1e-4 (centered `top1, ci_low, ci_high,
  median_rank, gap`; `cos_same`/`cos_same_raw` against `match_cos`); 24 look-alike rows.
- The 7 × 3 pivot of mean top1 per query language printed. `ls ... | wc -l` printed `3`.
- The three heatmaps were opened with Read: 7×7, diagonal grey, top1 asymmetric, gap symmetric.
- Two runs give byte-identical CSVs.
- `metrics.csv` is Kenji's run_core output from the same npz, copied from the main checkout's untracked file.

These numbers come from the pre-fix arrays (Arabic rendered wrong), so they are not recorded anywhere and
are only a sanity check: DINOv3-H all/clean/Latin top1 0.116/0.092/0.390, CLIP-B/16 0.097/0.038/0.407,
untrained ViT-B 0.042/0.012/0.173. Arabic is near chance in every model.

## Concerns

1. **Untracked files in this worktree, never staged:** `results/k3ngi-b/core/metrics.csv` (the copy) and
   this run's outputs (`crosslang_embeddings*.csv`, `crosslang/*.png`). In phase 2, merging the
   controller's committed `metrics.csv` will refuse to overwrite the untracked copy (as happened with the
   C02 report). I will delete the untracked `results/k3ngi-b/core/` files before that merge.
2. ADR-XL13: NaN counted as empty in addition to `""`/`None` (see Step 1). It is in the docstring and the
   C02 Notes. If you want the ADR text read strictly, it is a one-line change.
3. Cosmetic: `plot_heatmap` prints `-0.00` for tiny negative gaps (CLIP es→ja). I left it unchanged, since
   changing it was not part of this request.
4. The `--sources` reading: a narrowed run rewrites the CSVs with only the narrowed sources' rows
   (literal reading of "rewrites the whole CSV from every source it implements whose input exists
   (`--sources` narrows it)").
