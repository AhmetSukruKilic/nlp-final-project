# C02 report — lane A (`crosslang-cosine-a`)

Status: DONE_WITH_CONCERNS. Commit `60bcf1d C02: Scoring module src/crosslang.py with tests` (src/crosslang.py,
tests/test_crosslang.py, tasks/C02-scoring-module.md: Steps ticked, Notes filled; the task's Status line was left
for the controller). This report is not committed.

## What was built

`src/crosslang.py`: one scorer for every output (ADR-XL02), the look-alike split (XL03), agreement of
categorical outputs (XL05/XL06), reply normalization, the ADR-XL04 best-layer rule and the 7×7 heatmap. The
ranking (`top1, ci_low, ci_high, median_rank, gap, p`) is `src.vlm.layer_rows` called unchanged. The cosine
columns use `src.compare.similarity(centered=True/False)`. Importing the module loads neither torch nor
matplotlib.

`tests/test_crosslang.py`: 17 synthetic tests (the 15 named in the task, plus `test_constants` and
`test_import_does_not_load_torch`, which runs a subprocess). No downloads, no models.

## Public contract (frozen)

```python
LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")         # tuple(src.config.LANG_NAMES)
PAIRS = tuple(itertools.combinations(LANGS, 2))           # 21, earlier language first: ("en","es"), ...
LOOKALIKE_PAIRS = (("en","es"), ("en","fr"), ("es","fr"), ("ja","zh"))
CLEAN_PAIRS = (("ru","en"), ("ar","en"), ("ja","en"), ("zh","en"))  # stored (lang, "en"); each = both directions (8 ordered rows);
                                                                    # in PAIRS / pair_rows the pair is ("en", lang): match on the set
COGNATE = 0.5
COLUMNS = ("output","model","route","readout","stage","layer","lang_a","lang_b","n","cos_same","cos_diff",
           "cos_same_raw","cos_diff_raw","gap","top1","ci_low","ci_high","median_rank","p")
AGREEMENT_COLUMNS = ("lang_a","lang_b","n","same","ci_low","ci_high","chance_same","p","both_correct")  # extra, additive

pair_rows(E: dict[str, np.ndarray], against: np.ndarray | None = None) -> list[dict]
pair_rows_cross(Q: dict, C: dict) -> list[dict]
lookalike_rows(E: dict, words: dict[str, list[str]]) -> list[dict]
agreement_rows(outputs: dict[str, Sequence], correct: dict[str, np.ndarray] | None, n_perm=N_PERM_LAYER, seed=SEED) -> list[dict]
normalize_reply(text: str) -> str
best_layer(rows: pd.DataFrame) -> int
plot_heatmap(rows: pd.DataFrame, title: str, out_path) -> None
```

## What consumers (C03, C04, C05, C06, C07, C08, C09) should know

- **pair_rows rows**: keys `layer, lang_a, lang_b, n, cos_same, cos_diff, cos_same_raw, cos_diff_raw, gap, top1,
  ci_low, ci_high, median_rank, p`, which is `COLUMNS[5:]` in order. The family script adds `output, model,
  route, readout, stage`: `pd.DataFrame([{**meta, **r} for r in rows], columns=COLUMNS)`.
- **layer**: (n, layers, D) input → `layer` 0..L-1. (n, D) input is scored as (n, 1, D) and gets
  `layer = None` (ADR-XL09: layer only for LM and state). A CSV with both kinds makes the column float.
  Use `Int64` for `36` rather than `36.0` if that matters.
- **Order**: for each pair of PAIRS, for each layer, A→B then B→A. The `against` rows (`lang_b = "photo"`,
  one direction, languages in LANGS order) come after all pair rows.
- **E keys** must be languages: anything else raises `ValueError` (pass photos as `against`). Any subset of
  LANGS works. All arrays (and `against`) must have the same shape (`layer_rows` raises otherwise).
- **NaN**: a layer where a set does not vary keeps `layer_rows`' NaN scores, and its centered cosines are NaN.
  Raw cosines are still computed.
- **pair_rows_cross(Q, C)**: row (A, B) = Q[A] ranked against C[B], A != B, A in Q and B in C. That is 42
  ordered rows per layer for 7 languages, with cosine columns per direction. Same-language rows (pixels_en
  vs text_en) are not included.
- **lookalike_rows**: rows `[layer,] lang_a, lang_b, group ("look-alike" | "not"), n, top1_ab, top1_ba,
  cos_same`. Ranks are among all n concepts, centered. NaN for an empty group or a flat layer. `words[lang]`
  = that language's n words in concept order.
- **agreement_rows**: one row per unordered pair (21 for 7 languages), keys `AGREEMENT_COLUMNS`.
  `both_correct` is NaN when `correct is None`. Each pair draws from a fresh `np.random.default_rng(seed)`,
  so its numbers do not depend on the other pairs. `p = (1 + #shuffles with same >= observed) / (1 + n_perm)`,
  counted on integers. Outputs are compared with `==`: two equal empty replies count as the same.
- **normalize_reply**: lower-case → remove Unicode punctuation (category P*, removed rather than replaced by a
  space: "hot-dog" → "hotdog") → strip → drop one leading "a ", "an " or "the ". Inner whitespace is kept.
- **best_layer(df)**: keeps `route == "pixels"`, `readout == "last"`, `stage == "LM"` where those columns
  exist. It drops photo rows and rows without a layer. A layer with any NaN `top1` is skipped (so layer 0 of
  the last read-out is skipped). Highest mean `top1`; on a tie (within 1e-12) the earliest layer wins.
  Raises if nothing is left. Passing C04's whole CSV works.
- **plot_heatmap(df, title, path)**: df = one output/model/route/stage/layer (photo rows ignored). It raises if
  a language pair appears twice. Two panels: `top1` (Reds, 0-1, A→B) and centered `gap` (RdBu_r,
  symmetric). Rows = query A, columns = candidate B, values in the cells, diagonal grey. Creates the parent
  folder. Uses the Agg canvas, no pyplot, so the global backend is untouched.
- **Speed**: `pair_rows` uses `layer_rows`' defaults (1,000 permutations and 1,000 bootstrap resamples per
  row). There is no `n_perm` argument because the signature is frozen.

## Verification

Command run exactly as written, from the worktree root:

```
....................................................................     [100%]
68 passed in 4.04s
0          <- grep -c PASSED; exit 1, the chain stops here
```

`-q` followed by `-v` cancels out to the default verbosity, so pytest prints dots and no "PASSED" lines.
Nothing in `src/` or `tests/` can change that; the command needs `-q` dropped from its second pytest call.
The command was not edited. The remaining parts, run separately:

```
$ .venv/bin/python -m pytest tests/test_crosslang.py -v 2>&1 | grep -c PASSED
17
$ .venv/bin/python -c "import sys, src.crosslang as x; assert 'torch' not in sys.modules; assert len(x.PAIRS) == 21 and x.COGNATE == 0.5; print('ok', x.COLUMNS)"
ok ('output', 'model', 'route', 'readout', 'stage', 'layer', 'lang_a', 'lang_b', 'n', 'cos_same', 'cos_diff', 'cos_same_raw', 'cos_diff_raw', 'gap', 'top1', 'ci_low', 'ci_high', 'median_rank', 'p')
```

`tests/test_crosslang.py` also passes with `-W error`.

## Checks on real inputs (read-only)

- `lookalike_rows` on `data/translations.tsv` (the 50 manifest concepts): look-alike en-es 13, en-fr 15,
  es-fr 20, ja-zh 11, the same as ADR-XL03.
- On `results/k3ngi-b/embeddings/core_{dinov3_h,clip_b16,untrained_vitb}.npz`, `pair_rows(E, against=photo)`
  equals run_core's formulas (`topk_accuracy`, `bootstrap_ci`, median rank, `match_gap`, diagonal mean)
  exactly for all 13 lang→photo and lang→en pairs of all 3 models (max |diff| 0).
- **For C03:** those npz are not the arrays behind `results/ahmetsukrukilic/core/metrics.csv`. The concept
  list is the same, but for dinov3_h lang→en centered, fr top1 is 0.32 here against 0.30 there, ja 0.00
  against 0.02, and median ranks differ by 0.5-2. C03's "top1, ci_*, median_rank, gap match metrics.csv
  exactly" will fail on this user's npz. It needs the owner's npz, or a metrics.csv regenerated from these
  npz (`run_core --from-cache`).

## Concerns

1. The verification command's `grep -c PASSED` step cannot pass as written (`-q -v`). The fix belongs in the
   command, which the controller owns.
2. C03 parity: see above. The npz in this user's EMBEDDINGS_DIR differ from the owner's.
3. Branch base: `crosslang-cosine-a` sits at `1ef2911`, two ledger-only commits behind `crosslang-cosine`
   (`8f8706f` run ledger, `2c8ef0c` ADR-XL12). Neither touches the C02 files, so the merge is clean. This
   report's folder `split-run/` did not exist on this branch and was created here, uncommitted.
4. The readings the task leaves open (listed in the task Notes) cannot change a number on real data: `layer`
   None for 2-D input, per-pair rng in agreement, punctuation = Unicode P*, the NaN and tie handling in
   best_layer. They are written down, not decided silently.
