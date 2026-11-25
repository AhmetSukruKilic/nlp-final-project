# Z06 — Class labels in es, fr, ru from MUSE
REPO: this · Depends: ext: word-vectors E0 (MUSE dictionaries, task W02) · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" → "Labels: the 200 class names
rendered as images, in English, and in Spanish, French and Russian where the MUSE en-`l` dictionary has
the name (report coverage; no hand translation)".

Turn the 200 English class names into Spanish, French and Russian labels using only the MUSE dictionaries
that word-vectors' E0 ships, by the rule of ADR-ZL06, and commit the table so every label can be audited.

## Before / After

| | Today | After this task |
|---|---|---|
| A Spanish/French/Russian label for each of the 200 classes | only 50 hand translations (`data/translations.tsv`) | `data/zeroshot/labels.tsv`: the MUSE label or an empty cell, for all 200 classes |
| Coverage | unknown | printed and in the file: count of non-empty cells per language |
| Where a label came from | — | one rule: first target of the class's `word` in `en-{l}.txt` (ADR-ZL06) |

**Unchanged on purpose:** `data/translations.tsv` (Part I's hand translations; not used by C),
`src/vocab.py` (E0's file; import only), `data/paper_class_names.tsv`.

## Non-negotiables
- **Before any code: reconcile ADR-ZL08 with word-vectors' frozen E0 contract** (`.ledgers/word-vectors/`
  PLAN.md / E0 task files). If the function or file names differ, append an ADR here mapping onto theirs
  (e.g. inverting `<l>-en` splits if no `en-<l>` file is shipped) and note the coverage cost. Do not edit
  `src/vocab.py`; if E0 lacks something, raise it as a blocker in STATE.md.
- No hand translation, no LLM translation, no manual fix of a wrong-sense label (the error analysis in Z08
  shows them).
- ADR-ZL06 is proposed; if the owner superseded it, follow the superseding ADR.

## Context (anchors)
- ADR-ZL08 — the minimal interface: `src.vocab.load_muse(src, tgt, split="full") -> dict[str, list[str]]`
  (targets in file order), files `.downloads/muse/en-{es,fr,ru}.txt`.
- `src/concepts.py` — `load_class_names` :13 (200 rows, `word` = the English label).
- `src/spelling.py` — `spelling_similarity(word, english)` :24, for the `spelling_<l>` columns.
- `src/render.py` — `render_word` :13 (shrinks long or multi-word labels to 200 px; check every label
  renders).
- PLAN.md "Data and output contract" → `labels.tsv` columns.

## Files touched
- `scripts/build_zeroshot_labels.py` — create (`english_to(lang, words, muse) -> dict[str, list[str]]`,
  `pick_label(targets) -> str | None`, `main` writes the TSV and prints coverage)
- `tests/test_build_zeroshot_labels.py` — create
- `data/zeroshot/labels.tsv` — create (committed)
- `.ledgers/zeroshot-layers/DECISIONS.md` — edit (only if E0's contract differs from ADR-ZL08: append the
  mapping ADR)

## Steps
- [ ] Read word-vectors' E0 contract; record in `## Notes` the exact function and file names used.
- [ ] `english_to(lang, words, muse)`: for each `word`, `muse.get(word, [])` (exact lowercase match).
- [ ] `pick_label(targets)`: first target, stripped; `None` for an empty list.
- [ ] `main`: one row per class in `load_class_names()` order with `word, imagenet_index, en, es, fr, ru,
      spelling_es, spelling_fr, spelling_ru` (spelling to 3 decimals, empty where no label); render every
      label once with `render_word` to prove it draws (no file written); print coverage per language.
- [ ] Tests (synthetic dictionaries): first-target rule; missing word → empty; multi-target order kept;
      `en` column equals `word`; a word whose only target is empty string → not covered.
- [ ] Run `python -m scripts.build_zeroshot_labels`; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- `data/zeroshot/labels.tsv` has 200 rows; es/fr/ru cells are MUSE first targets or empty; coverage printed
  and recorded in `## Notes`.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.concepts import load_class_names
L = pd.read_csv("data/zeroshot/labels.tsv", sep="\t", keep_default_na=False)
assert list(L.columns) == ["word", "imagenet_index", "en", "es", "fr", "ru", "spelling_es", "spelling_fr", "spelling_ru"]
assert L.word.tolist() == [r["word"] for r in load_class_names()] and (L.en == L.word).all()
for l in ("es", "fr", "ru"):
    print(l, "coverage", (L[l] != "").sum(), "/ 200")
EOF
```

Expected: tests pass, then three coverage lines.

## Notes
