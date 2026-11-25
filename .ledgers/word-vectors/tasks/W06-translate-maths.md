# W06 — Translation maths on synthetic data
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, B "Translation without text" — the scoring and mapping functions of B1, B2,
"Metrics" and "Controls" (SPEC lines 207-218), with no real data.

All the arithmetic B and D1 rely on, as pure functions tested on synthetic spaces with a known answer:
ranks when a source word has several correct targets, P@k and MRR, Procrustes and ridge maps, the nested
learning-curve subsets, and the spelling and frequency groups. W07 (run) and W08 (D1) import these; this
task touches no real vector.

## Before / After

| | Today | After this task |
|---|---|---|
| "Is `perro` translated right if `dog` is rank 2 and `hound` rank 1?" | No code | `best_target_ranks` gives rank 1 (any listed target counts, SPEC line 205) |
| Fitting a map from a rotated copy of a space | No code | `procrustes(X, Y)` recovers the rotation (orthogonal to 1e-6); P@1 after mapping = 1.0 |
| Ridge strength | Unspecified | `fit_ridge` picks alpha from {0.01, 0.1, 1, 10, 100} by seeded 5-fold CV on the training pairs only |
| Two unrelated random spaces | — | P@1 near chance (the negative control) |

**Unchanged on purpose:** `src/compare.py` (reused: `center`, `bootstrap_ci`; not edited). No script,
no CSV.

## Non-negotiables
- Rank rule identical to `src.compare.correct_ranks` :27: rank = 1 + number of candidates strictly more
  similar than the best correct target (ties favour the correct answer, as in Part I).
- Preprocessing (ADR-WV08): `prepare(E) = unit_rows(center(E))`, centering over all rows given.
- Nothing in this module may look at test words while fitting: `fit_ridge` and `procrustes` take only
  training rows; CV folds come from `np.random.default_rng(seed)`.
- Pure numpy (scikit-learn is not needed here).

## Context (anchors)
- SPEC.md :204-218 (candidates, B1, B2, metrics, controls).
- `src/compare.py` — `center` :8, `correct_ranks` :27, `bootstrap_ci` :45.
- `scripts/run_core.py` :39 — `COGNATE = 0.5`, the threshold reused for `spell_lt_0.5` / `spell_ge_0.5`.
- `tests/test_compare.py` — test style (synthetic, seeded, one negative case per idea).

## Files touched
- `src/translate.py` — create (`unit_rows`, `prepare`, `cosine_scores(Q, C)`,
  `best_target_ranks(S, targets: list[list[int]]) -> np.ndarray`, `precision_at(ranks, k)`, `mrr(ranks)`,
  `top_k(S, k) -> np.ndarray`, `procrustes(X, Y) -> W`, `fit_ridge(X, Y, alphas=(0.01, 0.1, 1, 10, 100),
  n_folds=5, seed=0) -> (W, alpha)`, `nested_subsets(n_total, sizes, seed) -> dict[int, np.ndarray]`,
  `split_groups(spelling, zipf) -> dict[str, np.ndarray]` with keys `all`, `spell_lt_0.5`,
  `spell_ge_0.5`, `freq_low`, `freq_mid`, `freq_high`)
- `tests/test_translate.py` — create

## Steps
- [ ] Write the functions. `split_groups` cuts terciles with `np.quantile(zipf, [1/3, 2/3])`: low `<=`
      first cut, high `>` second cut, mid the rest.
- [ ] `procrustes`: `U, _, Vt = svd(X.T @ Y)`, `W = U @ Vt`; mapped = `X @ W`.
- [ ] `fit_ridge`: closed form `W = (XᵀX + αI)⁻¹ XᵀY`; CV mean squared error per alpha; refit on all
      training rows with the best alpha; ties go to the larger alpha.
- [ ] Tests: multi-target rank picks the best target; ties count in favour; `precision_at` and `mrr` on a
      hand-made rank vector; Procrustes recovers a random orthogonal `R` (`Y = X @ R + 0.01 noise`,
      200 × 32) and P@1 after mapping is 1.0; `W @ W.T ≈ I`; ridge on `Y = X @ A` (non-orthogonal `A`)
      reaches P@1 ≥ 0.95 on held-out rows and Procrustes does worse there; nested subsets are nested,
      seeded and of the right sizes; terciles are near-equal and cover every row once; spelling groups
      split at 0.5 exactly (0.5 goes to `spell_ge_0.5`); negative control: two unrelated random spaces
      give nearest-neighbour P@1 below 3/n averaged over 20 seeds.

## Definition of done
- `src/translate.py` exists with every function above, each covered by a test with a known answer.
- The full test suite passes.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_translate.py && .venv/bin/python -m pytest -q tests
```

Expected: both runs pass; `test_translate.py` has at least 9 tests.

## Notes
