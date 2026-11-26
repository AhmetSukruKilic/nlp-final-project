# C02 — Scoring module `src/crosslang.py` with tests
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

One scorer for every output (ADR-XL02): given one array per language, it returns the rows of the
"cos ledger" for all 21 language pairs. Also the look-alike split (XL03), agreement of categorical
outputs (replies, labels; XL05/XL06), reply normalization and the 7×7 heatmap. No model, no data run:
every family task (C03-C08) calls this.

## Before / After

| | Today | After this task |
|---|---|---|
| "Score these seven `(50, D)` arrays across languages" | Hand-written loops; Part I only scores lang→English, Part V only zh↔en | `pair_rows(E)` returns 42 rows per layer (21 pairs × 2 directions) with `cos_same, cos_diff, cos_same_raw, cos_diff_raw, gap, top1, ci_low, ci_high, median_rank, p` |
| "Do Spanish and French agree only on look-alike words?" | Only lang→English split exists in `run_core` | `lookalike_rows(E, words)` gives per-group `n, top1` both directions and `cos_same`, for en-es, en-fr, es-fr, ja-zh |
| "Do two languages give the same reply / label?" | No function | `agreement_rows(outputs, correct)` gives `same`, its interval, the shuffled-concept chance level, p, `both_correct` |
| A wrong scorer | Silent | Synthetic tests with known answers fail |

**Unchanged on purpose:** `src/compare.py`, `src/vlm.py` (`layer_rows` is called, not copied or
changed), `src/spelling.py`, every existing test.

## Non-negotiables
- `top1, ci_low, ci_high, median_rank, gap, p` come from `src.vlm.layer_rows` unchanged (it imports torch
  lazily only inside `VLM`, so importing `src.vlm` is cheap). No second implementation of the ranking.
- Cosine columns use `src.compare.similarity(..., centered=True/False)`: `cos_same` = mean diagonal,
  `cos_diff` = mean off-diagonal. On a layer where `layer_rows` returns NaN, the centered cosine columns
  are NaN too.
- Language order and pairs: `LANGS = tuple(src.config.LANG_NAMES)`; `PAIRS = tuple(itertools.combinations(LANGS, 2))`.
- `COGNATE = 0.5` defined here with a comment pointing to `scripts/run_core.py`:39; a test asserts it
  equals `scripts.run_core.COGNATE` (do not import `scripts` from `src`).
- Tests must not download anything or load a model.

## Context (anchors)
- `src/vlm.py` `layer_rows` :49 — `(n, layers, D)` in, one dict per layer out (`layer, n, top1, ci_low,
  ci_high, median_rank, gap, p`); NaN row if a set does not vary (:60).
- `src/compare.py` — `similarity` :21, `correct_ranks` :27, `match_gap` :37, `bootstrap_ci` :45,
  `permutation_pvalue` :85.
- `src/spelling.py` `spelling_similarity` :24.
- `scripts/run_core.py` :146-150 — the existing look-alike split (style to follow; rank among all 50).
- `scripts/run_core.py` `plot_heatmaps` :60 — plotting style (Agg backend, `RdBu_r`).
- `tests/test_compare.py`, `tests/test_vlm.py` — test style (synthetic data, known answers).

## Files touched
- `src/crosslang.py` — create:
  `LANGS`, `PAIRS`, `LOOKALIKE_PAIRS = (("en","es"),("en","fr"),("es","fr"),("ja","zh"))`, `CLEAN_PAIRS`,
  `COGNATE`, `COLUMNS` (ADR-XL02 order);
  `pair_rows(E: dict[str, np.ndarray], against: np.ndarray | None = None) -> list[dict]` (2-D arrays are
  scored as `(n, 1, D)`; `against` given = extra one-direction rows `lang_b = "photo"`; `E` may hold a
  subset of `LANGS`, pairs are those present);
  `pair_rows_cross(Q: dict, C: dict) -> list[dict]` (query route of A against candidate route of B, for
  `pixels_text`; all 42 ordered rows, cos columns per direction);
  `lookalike_rows(E, words: dict[str, list[str]]) -> list[dict]` (one row per pair in `LOOKALIKE_PAIRS`
  and group `look-alike`/`not`: `lang_a, lang_b, group, n, top1_ab, top1_ba, cos_same`; ranks among all
  50, centered; for `(n, layers, D)` input one row set per layer with a `layer` column);
  `agreement_rows(outputs: dict[str, Sequence], correct: dict[str, np.ndarray] | None, n_perm=N_PERM_LAYER, seed=SEED) -> list[dict]`;
  `normalize_reply(text: str) -> str`;
  `best_layer(rows: pd.DataFrame) -> int` (ADR-XL04 rule);
  `plot_heatmap(rows: pd.DataFrame, title: str, out_path) -> None`.
- `tests/test_crosslang.py` — create

## Steps
- [x] Write `pair_rows`: for each pair (A, B) in `PAIRS` with both present, call `layer_rows(E[A], E[B])`
      and `layer_rows(E[B], E[A])`, add `lang_a, lang_b` and the four cosine columns per layer.
- [x] Write `pair_rows_cross`, `lookalike_rows`, `agreement_rows` (same = mean of `out_a[i] == out_b[i]`;
      interval `bootstrap_ci` over concepts; chance = mean `same` over `n_perm` random
      permutations of B's concepts (`np.random.default_rng(seed)`); p = share of shuffles with `same >=` observed, `(1 + ge) / (1 + n_perm)`;
      `both_correct` when `correct` is given), `normalize_reply`, `best_layer`, `plot_heatmap`.
- [x] Tests (named): `test_pair_rows_identical_languages` (B = A + small noise → top1 = 1, gap > 0, p small);
      `test_pair_rows_shuffled_is_chance` (B rows permuted → top1 ≤ 0.1, p > 0.05: the negative case);
      `test_gap_equals_cos_same_minus_cos_diff`; `test_directions_share_cosines` (A→B and B→A cos equal);
      `test_two_d_equals_three_d`; `test_row_count_seven_languages` (42 rows per layer, 21 unordered);
      `test_nan_layer_stays_nan` (constant layer → NaN `top1` and NaN centered cosines);
      `test_against_rows` (`lang_b == "photo"`, 7 rows, one direction);
      `test_pair_rows_cross_matches_layer_rows`; `test_lookalike_groups` (hand-made words: "chien"/"chien" vs
      "dog"/"perro" split correctly, ja-zh "犬"/"犬" look-alike); `test_cognate_matches_run_core`;
      `test_agreement_identical_and_deranged` (same = 1 and p small; derangement → same = 0);
      `test_normalize_reply` ("The dog." → "dog", " An Acorn " → "acorn", "狗。" → "狗");
      `test_best_layer_earliest_tie`; `test_plot_heatmap_writes_file` (tmp_path).

## Definition of done
- `from src.crosslang import pair_rows` works without torch being imported at module import.
- All new tests pass; the 51 existing tests still pass.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q tests/test_crosslang.py -v 2>&1 | grep -c PASSED && .venv/bin/python -c "
import sys, src.crosslang as x
assert 'torch' not in sys.modules, 'torch imported at module import'
assert len(x.PAIRS) == 21 and x.COGNATE == 0.5
print('ok', x.COLUMNS)"
```

Expected: all tests pass (51 + the new ones); a PASSED count of at least 15; `ok` and the column list.

## Notes
2026-11-25, lane A (branch `crosslang-cosine-a`).

**Built.** `src/crosslang.py`: the contract names and signatures exactly as in "Files touched", plus one
extra constant `AGREEMENT_COLUMNS` (the `agreement_rows` keys in order). The ranking is `layer_rows`
called as is. The cosine columns use `similarity(..., centered=True/False)`. Importing the module loads
neither torch nor matplotlib (matplotlib is imported inside `plot_heatmap`, Agg canvas, no pyplot).
`tests/test_crosslang.py`: 17 tests (the 15 named ones, `test_constants`, `test_import_does_not_load_torch`).
Full suite 68 passed (51 + 17). The new file also passes with `-W error` (no warnings).

**Readings the task leaves open (none changes a number on real data):**
- (n, D) input gets `layer = None` in `pair_rows`/`pair_rows_cross`, because ADR-XL09 says `layer` only for
  LM and state. `lookalike_rows` has no `layer` key for (n, D) input, as the task says.
- Keys outside `LANGS` raise `ValueError`. Photos go in through `against`.
- `agreement_rows`: each pair gets a fresh `np.random.default_rng(seed)`, as `permutation_pvalue` and
  `bootstrap_ci` do per row, so a pair's numbers do not depend on which other pairs are present. `p`
  compares integer counts (exact). Two equal empty replies count as "same" (the spec read literally).
- `normalize_reply`: punctuation means Unicode category P* and is removed, not replaced by a space
  ("hot-dog" → "hotdog"). Inner whitespace is left as is.
- `best_layer`: keeps `route == "pixels"`, `readout == "last"`, `stage == "LM"` where those columns exist.
  It drops photo rows and rows without a layer. A layer with any NaN `top1` has no mean and is skipped.
  Means within 1e-12 count as a tie, and the earliest layer wins.
- `plot_heatmap`: `Reds` 0-1 for `top1`, `RdBu_r` symmetric for `gap`, values written in the cells,
  diagonal grey. It raises if a language pair appears twice (more than one layer passed in).

**Checks on real inputs (read-only, nothing written):** `lookalike_rows` on `data/translations.tsv` gives
look-alike counts en-es 13, en-fr 15, es-fr 20, ja-zh 11 (as ADR-XL03). On the 3 `core_*.npz` in this
user's `EMBEDDINGS_DIR`, `pair_rows(E, against=photo)` equals run_core's formulas (`topk_accuracy`,
`bootstrap_ci`, median rank, `match_gap`, diagonal mean) exactly on all 13 lang→photo and lang→en pairs
(max |diff| 0). **For C03:** those npz are not the arrays behind `results/ahmetsukrukilic/core/metrics.csv`.
For dinov3_h, fr→en top1 is 0.32 here against 0.30 there, and ja→en 0.00 against 0.02. So C03's "match
metrics.csv exactly" needs the owner's npz, or a metrics.csv made from the same npz.

**Verification.** The command run as written: the full suite passes (68), then `grep -c PASSED` prints 0
and stops the chain. `-q` and `-v` together cancel out to the default verbosity, so pytest prints dots,
not PASSED lines. No code change can fix that. Run separately: `pytest tests/test_crosslang.py -v |
grep -c PASSED` → 17, and the import check prints `ok` and the 19 columns.

ADR-XL13 follow-up (2026-11-25): in `agreement_rows` an empty output (`""`, `None`, and a float NaN, which is
how pandas reads an empty CSV cell) never agrees, not even with another empty one, in `same` and in every
shuffle. `n` stays the number of concepts, and integer labels (0 included) are unaffected. New test
`test_agreement_empty_output_never_agrees`; suite 69 passed.
