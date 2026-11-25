# V03 — `src/agreement.py`: shared neighbours, CKA, shuffled baselines
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` Part V, "route agreement between `pixels` and `text`: shared 10 nearest neighbours
and linear CKA, each with a shuffled-label baseline (1,000 permutations)" (:285-288) and the "New code"
line naming `src/agreement.py` "with tests on synthetic data" (:298-299).

Pure numpy, no model. V04 calls it on the 500-word hidden states.

## Before / After

| | Today | After this task |
|---|---|---|
| A caller has two sets of vectors for the same words, by layer | no way to score whether they share similarity structure | `agreement_rows(X, Y)` returns, per layer, shared-NN, CKA, their shuffled means and one-sided p |
| Two sets that are the same up to rotation and scale | — | CKA 1.0, shared NN 1.0, p at its minimum |
| Two unrelated sets | — | shared NN near k/(n−1), CKA near its shuffled mean, p large |
| A layer where one set is constant | — | NaN row, as `layer_rows` |

**Unchanged on purpose:** `src/compare.py`, `src/vlm.py` (`layer_rows`), every existing test.

## Non-negotiables
- Method exactly as ADR-VC03 (k = 10, self excluded, centered cosine, Gram-matrix CKA, row shuffles of Y,
  p = (1 + #{null ≥ obs − 1e-12}) / (1 + n_perm)).
- Seeds only through arguments defaulting to `SEED`; permutations from one `np.random.default_rng(seed)`.
- Must run 37 layers x 2 read-outs x 1,000 permutations at n = 500 in minutes, not hours: compute Gram
  matrices once per layer and permute indices, never re-center or re-normalize inside the loop.

## Context (anchors)
- `src/compare.py` — `center` :8 (reuse), `permutation_pvalue` :85 (p convention to match).
- `src/vlm.py` — `layer_rows` :49-70 (input shape `(n, layers, D)`, NaN rule :60, dict-per-layer return),
  `N_PERM_LAYER = 1000` :30.
- `tests/test_vlm.py` — `test_layer_rows_*` :22-44, the synthetic style to follow.
- ADR-VC03 in `DECISIONS.md`.

## Files touched
- `src/agreement.py` — create
- `tests/test_agreement.py` — create

## Steps
- [ ] `knn(X, k) -> (n, k) int`: rows of the centered, L2-normalized X; cosine matrix with the diagonal set
      to −inf; indices of the k largest per row (stable: `np.argsort(-S, axis=1, kind="stable")[:, :k]`).
- [ ] `shared_nn(X, Y, k=10) -> float` and `linear_cka(X, Y) -> float` (centered; K = XXᵀ, L = YYᵀ;
      ⟨K, L⟩ / (‖K‖‖L‖)).
- [ ] `agreement_rows(X, Y, k=10, n_perm=N_PERM_LAYER, seed=SEED) -> list[dict]` for `(n, layers, D)`
      inputs with equal shape (else `ValueError`): per layer `layer, n, k, shared_nn, shared_nn_null,
      shared_nn_p, cka, cka_null, cka_p`; NaN row when `np.ptp` of either set is 0 everywhere. Null: for
      each permutation π, Y-neighbours become `inv[nnY[π]]` (inv = inverse of π) and CKA uses `L[π][:, π]`;
      the same π for both scores. Use one rng per call so each layer sees the same permutations.
- [ ] Tests: (1) Y = X @ random orthogonal x 3 + 7 → cka ≈ 1, shared_nn = 1, both p = 1/(1+n_perm);
      (2) independent Gaussian X, Y (n = 100) → shared_nn < 0.1, both p > 0.05, |cka − cka_null| small;
      (3) two-layer input where layer 0 is independent and layer 1 related → order and values per layer;
      (4) constant layer → all NaN; (5) shape mismatch and k ≥ n raise; (6) same seed → identical rows.
- [ ] Time it in `## Notes`: `agreement_rows` on random (500, 37, 2048) float32, n_perm = 1000.

## Definition of done
- All six tests pass; the 500 x 37 x 2048 timing is under 10 minutes on the Mac.
- No existing test changes.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q tests/test_agreement.py -v | tail -8
```

Expected: the whole suite passes (51 + the new tests), and the agreement tests are listed as passed.

## Notes
