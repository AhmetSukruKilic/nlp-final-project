# W08 — Which words translate: D1 logistic regression
REPO: this · Depends: W01, W02, W03, W04, W05, W06 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, D "Why it works", D1 only (SPEC lines 246-251, output line 256). D2 belongs
to `.ledgers/zeroshot-layers/`.

Tests the paper's guess that reading comes from text seen in training photos: if so, a word's frequency
should predict whether B1 translates it even after its spelling is accounted for. One L2 logistic
regression per (vision model, language) on five standardized word properties, with bootstrap intervals
and cross-validated AUC.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does frequency matter once spelling is controlled, for DINOv3-H in Spanish?" | Unknown (FINDINGS "Next": "Test whether hits follow word frequency") | `why_regression.csv` row `dinov3_h, es, zipf`: coefficient with a 95% bootstrap interval |
| "How predictable is success at all?" | — | `auc` column: 5-fold cross-validated AUC per (model, language) |
| Russian, where spelling similarity is 0 for every word | A naive fit divides by zero | `spelling_similarity` and `ngram_cosine` rows for Russian have empty `coef`, the other three are fitted |

**Unchanged on purpose:** `translation.csv` (W07; not read: D1 recomputes B1 ranks itself, over more
words), `src/translate.py` and `src/render.py` (imported only).

## Non-negotiables
- Method exactly as SPEC D1 plus the W01 "Details fixed" paragraph (ADR-WV10): outcome = B1 rank 1 (any
  target) for all 3,000 kept source words of the language against all 7,783 English candidates;
  features `zipf, length, spelling_similarity, ngram_cosine, font_size`, standardized per fit; a zero-
  variance feature is dropped for that fit; `LogisticRegression(penalty="l2", C=1.0, max_iter=1000)`;
  1,000 bootstrap refits (redraw a resample with one class only), percentile 2.5 / 97.5;
  `StratifiedKFold(5, shuffle=True, random_state=SEED)` AUC; skip a fit with fewer than 10 positives or
  10 negatives and print why.
- Coefficients are on standardized features (one standard deviation), and the docstring says so.
- No test word is treated differently from a train word here (B1 fits nothing).

## Context (anchors)
- SPEC.md :246-251, :256-257.
- `src/translate.py` (W06) — `prepare`, `cosine_scores`, `best_target_ranks`.
- `src/render.py` (W03) — `fit_font_size(text, font_path, font_size)`; `src/config.py` — `FONTS` :58,
  `FONT_SIZE` :62.
- `src/textvec.py` (W05) — `ngram_vectorizer`, `ngram_cosine` (max over the word's targets).
- `src/vocab.py` (W02) — `load_vocab`, `load_pairs`; `src/wordvec.py` (W04) — `load_space`.
- `tests/test_spelling.py` :21 — Cyrillic vs Latin similarity is exactly 0.0.

## Files touched
- `src/why.py` — create (`standardize(X) -> (Z, kept_columns)`, `fit_l2_logistic(Z, y)`,
  `bootstrap_coefs(Z, y, n_boot, seed)`, `cv_auc(Z, y, n_folds, seed)`)
- `scripts/run_why.py` — create
- `tests/test_why.py` — create
- `results/<user>/core/why_regression.csv` — create (`model, lang, feature, coef, ci_low, ci_high, auc,
  n, n_pos`)

## Steps
- [ ] `src/why.py` functions as above, scikit-learn inside.
- [ ] Tests (synthetic, seeded): a feature that drives `y` gets a positive coefficient whose interval
      excludes 0, a pure-noise feature's interval includes 0; a constant column is dropped and reported;
      AUC near 1.0 for a separable set and near 0.5 for random labels (negative case); bootstrap is
      deterministic for a fixed seed.
- [ ] `scripts/run_why.py`: per vision model and language, compute B1 ranks for all kept source words,
      the five features, fit, write rows (one per feature, `auc`, `n`, `n_pos` repeated); print a
      compact table of `zipf` coefficients and AUCs.
- [ ] Run twice, `cmp`; run the `verify-experiment` skill; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).
- [ ] In Notes, say for which (model, language) the `zipf` interval excludes 0 with spelling in the
      model, and that `font_size` and `length` are close to collinear (report their correlation).

## Definition of done
- `why_regression.csv` has 3 models × 3 languages × 5 features = 45 rows (empty `coef` where a feature
  was dropped or a fit skipped, with the reason in Notes).
- Second run byte-identical.

## Verification
```bash
c=$(.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)") && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_why && t=$(mktemp -d) && cp "$c/why_regression.csv" "$t/" && .venv/bin/python -m scripts.run_why > /dev/null && cmp "$c/why_regression.csv" "$t/why_regression.csv" && .venv/bin/python - "$c" <<'EOF'
import sys
import pandas as pd
df = pd.read_csv(f"{sys.argv[1]}/why_regression.csv")
assert list(df.columns) == ["model", "lang", "feature", "coef", "ci_low", "ci_high", "auc", "n", "n_pos"]
assert len(df) == 45 and set(df.feature) == {"zipf", "length", "spelling_similarity", "ngram_cosine", "font_size"}
ru = df[(df.lang == "ru") & df.feature.isin(["spelling_similarity", "ngram_cosine"])]
assert ru.coef.isna().all(), "Russian spelling features must be dropped (constant 0)"
ok = df.dropna(subset=["coef"])
assert ((ok.ci_low <= ok.coef) & (ok.coef <= ok.ci_high)).all() and ok.auc.between(0, 1).all()
print(df[df.feature == "zipf"][["model", "lang", "coef", "ci_low", "ci_high", "auc", "n_pos"]].to_string(index=False))
EOF
```

Expected: tests pass, `cmp` silent, a 9-row table of `zipf` coefficients.

## Notes
