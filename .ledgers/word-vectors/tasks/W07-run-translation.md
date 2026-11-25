# W07 — Translation run: B1, B2, baselines, splits
REPO: this · Depends: W01, W02, W04, W05, W06 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, B "Translation without text", B1 and B2 with baselines, controls and outputs
(SPEC lines 201-223). B3 is deferred (ADR-WV01).

Answers "can a vision model translate words it was never taught?" for es → en, fr → en, ru → en and
three models, next to the text ceiling (fastText) and the form-only translator (n-grams), split by
whether the right answer is spelled alike. The output is the table the report quotes.

## Before / After

| | Today | After this task |
|---|---|---|
| "What share of Spanish test words does DINOv3-H translate right with no training?" | Unknown | `translation.csv` row `dinov3_h, es_en, nn, 0, all`: `p_at_1` with a 95% interval |
| "And when the right answer is not spelled alike?" | Only for 50 concepts (FINDINGS section 2) | Row with `split_group = spell_lt_0.5`, about two thirds of the Spanish test words |
| "Does a learned map help, and how many pairs does it need?" | — | `procrustes` and `ridge` rows at `n_train` 250, 500, 1,000, 2,000 |
| "Is it better than just picking the most similarly spelled English word?" | — | `ngram, <pair>, nn` rows on the same queries; printed side by side at the end |
| Error analysis | — | `translation_examples.csv`: source, top 5 predictions, correct targets, rank |

**Unchanged on purpose:** every Part I output in `results/<user>/core/`; the caches (read only);
`src/translate.py` (W06; edit only if a missing pure function is needed, and then with its test).

## Non-negotiables
- Method exactly as SPEC B plus the W01 "Details fixed" paragraph (ADR-WV07, WV08, WV12). If SPEC and
  this file disagree, SPEC wins; if SPEC is silent, stop and append an ADR before running.
- Queries: test-split source words covered by fastText with at least one target covered by English
  fastText. Same queries for every method within a pair. Candidates: all English vocabulary words.
- Training pairs for B2 come from the train split only; one pair per source word (first listed target);
  nested subsets from `nested_subsets(2000, (250, 500, 1000, 2000), SEED)`.
- A claim of translation rests on `spell_lt_0.5` rows only, and for Russian on all rows (SPEC
  :217-218). The printed summary says this.
- Output columns, in order: `model, pair, method, n_train, split_group, n, p_at_1, p_at_5, mrr, ci_low,
  ci_high`. Floats `%.4f`. Rows sorted by `pair, model, method, n_train, split_group`.

## Context (anchors)
- Related, not blocking: `.ledgers/crosslang-cosine/` C03 writes `results/<user>/core/crosslang_embeddings.csv`,
  the same nearest-neighbour translation on the 50 test concepts (rows `lang_a ∈ {es, fr, ru}`, `lang_b = en`,
  models `dinov3_h`, `clip_b16`, `untrained_vitb`). If it exists, it is the small-scale preview of this run.
- SPEC.md :201-223.
- `src/translate.py` (W06) — `prepare`, `cosine_scores`, `best_target_ranks`, `precision_at`, `mrr`,
  `top_k`, `procrustes`, `fit_ridge`, `nested_subsets`, `split_groups`.
- `src/wordvec.py` (W04) — `load_space(model, lang)`, `vocab_words(lang)`.
- `src/textvec.py` (W05) — `ngram_vectorizer`, `ngram_vectors`.
- `src/vocab.py` (W02) — `load_vocab(lang)` (`split`, `zipf`, `spelling_similarity`), `load_pairs(lang)`.
- `src/compare.py` — `bootstrap_ci` :45; `src/config.py` — `CORE_DIR` :30, `N_BOOT` :65, `SEED` :66.

## Files touched
- `scripts/run_translation.py` — create (docstring: command, inputs, outputs, run time)
- `results/<user>/core/translation.csv` — create
- `results/<user>/core/translation_examples.csv` — create (`model, pair, method, n_train, source, top5,
  correct, rank`; `top5` and `correct` space-separated; rows for `nn` and for both maps at `n_train =
  2000`, plus the two baselines)
- `src/translate.py`, `tests/test_translate.py` — edit (only if a pure function is missing)

## Steps
- [ ] If `crosslang_embeddings.csv` exists, copy its es/fr/ru → en `top1` per model into `## Notes`
      **before** running (the preview). After the run, add one line per pair: B1 `p_at_1` (`nn`, `n_train=0`,
      `all` and `spell_lt_0.5`) next to the preview, and whether the 3,000-word result agrees. Different
      candidate sets (50 vs 7,783) mean different chance levels; compare above-chance, not raw numbers.
- [ ] Load per pair: source vectors and English vectors per model (`prepare` over the whole vocabulary
      of each language), fastText (uncovered English candidates get `-inf`), n-gram vectors.
- [ ] Build the query set and the target index lists; print `n` per pair and how many test words were
      dropped for fastText coverage.
- [ ] B1 (`nn`) for the three vision models and both baselines; B2 (`procrustes`, `ridge`) for the vision
      models at each `n_train`; record the chosen ridge alpha per row in the printout.
- [ ] For each row and each `split_group` with `n > 0`: P@1, P@5, MRR, interval on P@1.
- [ ] Write both CSVs; print a summary: per pair, `spell_lt_0.5` P@1 for dinov3_h nn, best B2 at 2,000,
      fastText, n-gram, untrained.
- [ ] Run twice and `cmp` (the verification does it); run the `verify-experiment` skill;
      check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- `translation.csv` has rows for 3 pairs × (3 vision models × (1 + 2 × 4) + 2 baselines) methods, each
  for every non-empty `split_group`; `translation_examples.csv` exists.
- Second run byte-identical.
- The Notes say, per pair, whether DINOv3-H beats the form-only translator on `spell_lt_0.5` (Russian:
  all rows), with intervals.

## Verification
```bash
c=$(.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)") && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_translation && t=$(mktemp -d) && cp "$c/translation.csv" "$c/translation_examples.csv" "$t/" && .venv/bin/python -m scripts.run_translation > /dev/null && cmp "$c/translation.csv" "$t/translation.csv" && cmp "$c/translation_examples.csv" "$t/translation_examples.csv" && .venv/bin/python - "$c" <<'EOF'
import sys
import pandas as pd
df = pd.read_csv(f"{sys.argv[1]}/translation.csv")
assert list(df.columns) == ["model", "pair", "method", "n_train", "split_group", "n", "p_at_1", "p_at_5", "mrr", "ci_low", "ci_high"]
assert set(df.pair) == {"es_en", "fr_en", "ru_en"}
assert set(df.model) == {"dinov3_h", "clip_b16", "untrained_vitb", "fasttext", "ngram"}
assert set(df[df.method != "nn"].n_train) == {250, 500, 1000, 2000}
assert ((df.p_at_5 >= df.p_at_1) & df.p_at_1.between(0, 1) & (df.ci_low <= df.p_at_1) & (df.p_at_1 <= df.ci_high)).all()
assert (df[df.split_group == "all"].groupby("pair").n.nunique() == 1).all(), "methods scored on different queries"
assert df[(df.pair == "ru_en") & (df.split_group == "spell_ge_0.5")].empty
print(df[(df.split_group == "spell_lt_0.5") | (df.pair == "ru_en") & (df.split_group == "all")]
      .query("method == 'nn' or n_train == 2000").pivot_table(index=["pair", "model"], columns="method", values="p_at_1").round(3))
EOF
```

Expected: tests pass, both `cmp` silent, a small table of P@1 on the form-controlled rows.

## Notes
