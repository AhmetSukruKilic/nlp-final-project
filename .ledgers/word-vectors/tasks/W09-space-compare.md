# W09 — Space comparison with fastText: A3
REPO: this · Depends: W01, W02, W04, W05 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, A "Vision word vectors against text word vectors", A3 only (SPEC lines
190-194). A1 and A2 are in a separate plan; this task's output is a separate file (ADR-WV11, proposed).

Asks whether the vision model's word space is shaped like a text model's, in all four languages, once
spelling and length are taken out: Spearman correlation between the two models' pairwise cosines over
1,000 sampled words, the partial correlation controlling for form, and a Mantel permutation p.

## Before / After

| | Today | After this task |
|---|---|---|
| "Do DINOv3-H's Spanish word neighbours look like fastText's?" | Unknown | `intrinsic_a3.csv` row `dinov3_h, es, space_spearman`: Spearman over 499,500 word pairs, Mantel p |
| "Is that just shared spelling?" | — | Row `space_partial`: the same after removing n-gram cosine and length difference |
| "How much does form alone explain?" | — | Row `ngram, <lang>, space_spearman`: n-gram space against fastText |
| The A1/A2 plan's `intrinsic.csv` | Not written by this ledger | Still not written here; `intrinsic_a3.csv` has the same columns so it can be appended |

**Unchanged on purpose:** `results/<user>/core/intrinsic.csv` (not created or written here),
`src/intrinsic.py` and `scripts/run_intrinsic.py` (names reserved for the A1/A2 plan).

## Non-negotiables
- Method exactly as SPEC A3 plus the W01 "Details fixed" paragraph (ADR-WV11): 1,000 words per language
  drawn with `np.random.default_rng(SEED)` from the vocabulary words covered by fastText (same sample for
  every model); vision and fastText vectors centered over their whole vocabulary (fastText: over its
  covered words); all `n(n-1)/2` pairs; partial = Pearson correlation of ranks after least-squares
  removal of the ranks of n-gram cosine and absolute length difference (plus intercept); Mantel = permute
  the vision model's word labels 1,000 times, recompute the statistic, one-sided p = (1 + count ≥ observed)
  / (1 + 1000).
- Use precomputed rank vectors and a QR projection of the covariates, so each permutation is a reindex
  plus two matrix-vector products (SPEC budget: under 5 minutes; 1,000 × 500k pairs × 32 rows is too
  slow done naively).
- Columns `model, lang, test, n, score, p` exactly (as SPEC line 197); `n` = number of words (1,000).

## Context (anchors)
- SPEC.md :190-199.
- `src/wordvec.py` (W04) — `load_space(model, lang)`; `src/textvec.py` (W05) — `ngram_vectorizer`,
  `ngram_cosine`; `src/vocab.py` (W02) — `load_vocab` (`length`).
- `src/compare.py` — `center` :8; `scipy.stats.rankdata` for ranks.
- `src/config.py` — `SEED` :66, `CORE_DIR` :30.

## Files touched
- `src/space_compare.py` — create (`upper_pairs(M) -> 1-D`, `pair_cosines(E)`, `spearman(x, y)`,
  `residualize(r, covariates)`, `partial_spearman(x, y, covariates)`, `mantel(X_mat, Y_mat, n_perm, seed,
  covariates=None) -> (score, p)`)
- `scripts/run_space_compare.py` — create
- `tests/test_space_compare.py` — create
- `results/<user>/core/intrinsic_a3.csv` — create

## Steps
- [ ] `src/space_compare.py` as above; `mantel` permutes rows and columns of `X_mat` together.
- [ ] Tests (synthetic, seeded): two spaces built from one latent space correlate strongly with
      p < 0.01 (1,000 permutations); two independent spaces give p roughly uniform (mean over 30 seeds between 0.35 and
      0.65; negative case); when both spaces share only a covariate, Spearman is high and the partial
      correlation near 0; `upper_pairs` returns `n(n-1)/2` values in a fixed order.
- [ ] `scripts/run_space_compare.py`: sample, build the matrices, rows for `dinov3_h`, `clip_b16`,
      `untrained_vitb` (both tests) and `ngram` (`space_spearman` only); write CSV (`%.4f`), print it.
- [ ] Run twice, `cmp`; run the `verify-experiment` skill; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged); record the run
      time in Notes.

## Definition of done
- `intrinsic_a3.csv` has 4 languages × (3 × 2 + 1) = 28 rows.
- Second run byte-identical; run time under 5 minutes on the Mac.

## Verification
```bash
c=$(.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)") && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_space_compare && t=$(mktemp -d) && cp "$c/intrinsic_a3.csv" "$t/" && .venv/bin/python -m scripts.run_space_compare > /dev/null && cmp "$c/intrinsic_a3.csv" "$t/intrinsic_a3.csv" && .venv/bin/python - "$c" <<'EOF'
import sys
import pandas as pd
df = pd.read_csv(f"{sys.argv[1]}/intrinsic_a3.csv")
assert list(df.columns) == ["model", "lang", "test", "n", "score", "p"] and len(df) == 28
assert set(df.lang) == {"en", "es", "fr", "ru"} and (df.n == 1000).all()
assert df.p.between(1 / 1001 - 1e-9, 1).all() and df.score.between(-1, 1).all()
print(df.pivot_table(index=["model", "test"], columns="lang", values="score").round(3))
EOF
```

Expected: tests pass, `cmp` silent, a 7-row table of scores.

## Notes
