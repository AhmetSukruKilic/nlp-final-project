# Z04 — Zero-shot metrics module
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" → the metric definitions
(photo → label: top-1, top-5, MRR, macro P/R/F1; label → photo: mAP, P@10) and the `src/zeroshot.py`
module named in "Order and split".

Pure functions on similarity matrices, tested on synthetic data with known answers. No model, no data
file. Z08 calls them. Can run now, in parallel with D2 and Z05.

## Before / After

| | Today | After this task |
|---|---|---|
| Score a photos x labels similarity matrix | not possible: `src/compare.py` needs square, equal-shape matrices (`cross_cosine` :14) | `src.zeroshot` returns top-1, top-5, MRR, macro P/R/F1, per-class P/R/F1 and top confusion, mAP, P@10 for any `(n_photos, n_labels)` matrix |
| A class no photo is assigned to | — | precision 0, F1 0, counted in the macro mean (ADR-ZL05) |
| Ties | — | count for the correct class, as `correct_ranks` |

**Unchanged on purpose:** `src/compare.py` (no edits), every existing test.

## Non-negotiables
- numpy only (scikit-learn is not installed; do not add it — `requirements.txt` is qwen-lora's file).
- Conventions exactly as PLAN.md "Metrics (C)": rank = `(S > S_true).sum() + 1`; MRR = mean 1/rank;
  macro = unweighted mean over candidate classes; AP over all candidate photos with the class's photos
  relevant.
- Proposed ADR-ZL05 sets the tie/zero-precision rules; they are cheap to change, so code them as named
  constants/branches with a test each.

## Context (anchors)
- `src/compare.py` — `center` :8, `cross_cosine` :12–18 (square only), `correct_ranks` :27–29 (tie rule
  to copy).
- PLAN.md "Metrics (C)" and "Data and output contract" (`zeroshot.csv`, `zeroshot_per_class.csv` columns).
- `tests/test_compare.py` — style for synthetic tests.

## Files touched
- `src/zeroshot.py` — create
- `tests/test_zeroshot.py` — create

## Steps
- [ ] `cosine(A, B) -> (len(A), len(B))` for any shapes; `center_on(X, mean)` (subtract a given mean).
- [ ] `photo_to_label(S, photo_class) -> dict`: `S` `(n_photos, n_labels)`, `photo_class` int array of
      label indices; returns `n, top1, top5, mrr, macro_p, macro_r, macro_f1` and `per_class` (list of
      dicts `class, precision, recall, f1, top_confusion`; `top_confusion` = most frequent wrong
      prediction for that class's photos, `-1` if none wrong).
- [ ] `label_to_photo(S, photo_class) -> dict`: ranks photos per label (column of `S`); returns `n`
      (labels), `map`, `p_at_10`.
- [ ] `chance_top1(n_labels) = 1 / n_labels`.
- [ ] Tests: perfect diagonal-block S → all metrics 1.0; a permuted S where every photo of class 0 is
      predicted as class 1 → recall 0 for class 0, precision 0 for never-predicted class, `top_confusion`
      = 1; a tie between true and wrong label counts as rank 1 (negative case: a strictly higher wrong
      label gives rank 2); AP of a hand-computed 2-class example (e.g. relevant at ranks 1 and 3 of 4 →
      (1 + 2/3) / 2); `p_at_10` with 20 relevant photos of which 7 in the top 10 → 0.7; shape errors raise
      `ValueError`.

## Definition of done
- `src/zeroshot.py` computes every SPEC C metric for rectangular matrices; tests pin each convention.
- No existing file changed.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q tests/test_zeroshot.py -v \
  && test -z "$(git diff --name-only main -- src/compare.py requirements.txt)"
```

Expected: all tests pass, no changed file listed.

## Notes
