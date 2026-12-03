# V02 — Paper vocabulary and the 500 agreement words
REPO: this · Depends: — · Status: todo (needs ADR-VC02 confirmed)
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` Part V, "Route agreement … uses 500 English words from the paper's vocabulary"
(:280-281).

The paper's vocabulary is not in the repo. This task brings it in (one TSV, MIT, pinned commit) and adds a
seeded function that returns the same 500 words every time. V04 uses them.

## Before / After

| | Today | After this task |
|---|---|---|
| Someone needs "the paper's vocabulary" | nothing in `data/`; `legacy/data/vocab_en.json` is our own 265 words | `data/paper_vocabulary.tsv`, byte-identical to the paper's `lexicon/vocabulary.tsv` at `0651a533` |
| Someone asks for the 500 agreement words | no way to get them | `agreement_words()` returns 500 distinct words, sorted, same list on every call |
| The pool | — | 1,289 rows (all lists except `brands`, `pseudowords`) |

**Unchanged on purpose:** `data/paper_class_names.tsv`, `N_CONCEPTS`, `SAMPLE_SEED`, `src/concepts.py`,
`legacy/`.

## Non-negotiables
- The TSV is committed unchanged (no re-sorting, no edits); its provenance goes in a comment in
  `src/config.py`, as for `CLASS_NAMES_PATH`.
- Do not use `legacy/data/vocab_en.json`.
- Use `SEED` from `src/config.py`; never a literal seed.

## Context (anchors)
- Source URL (checked 2026-11-25):
  `https://raw.githubusercontent.com/gjoelbye/vision-word-semantics/0651a533d6fe5cb19c007ce9fea9afb9822582ca/lexicon/vocabulary.tsv`
  — 1,562 lines (header + 1,561), tab-separated, columns `list, item, item_role, word, category,
  spelling_cluster, concreteness`; empty fields are empty strings (read with `dtype=str,
  keep_default_na=False` or `csv.DictReader`).
- `src/config.py` — `CLASS_NAMES_PATH` :35 with provenance comment :33-34; `SEED` :66.
- `src/concepts.py` — `sample_concepts` :20-26, the seeded-draw pattern (sort, `default_rng(seed).choice`,
  sort indices).
- `tests/test_concepts.py` — test style for loaders.
- ADR-VC02 in `DECISIONS.md`.

## Files touched
- `data/paper_vocabulary.tsv` — create (downloaded, unchanged)
- `src/config.py` — edit (add `PAPER_VOCAB_PATH`, `PAPER_VOCAB_COMMIT`, `N_AGREEMENT_WORDS = 500`,
  `AGREEMENT_EXCLUDE_LISTS = ("brands", "pseudowords")`, with a provenance comment)
- `src/paper_vocab.py` — create (`load_paper_vocabulary(path)`, `agreement_words(n, seed, path)`)
- `tests/test_paper_vocab.py` — create

## Steps
- [ ] Download the URL above to `data/paper_vocabulary.tsv` (`curl -fsSL -o …`). Check: 1,562 lines,
      header as above, `word` unique.
- [ ] Add the four constants to `src/config.py` after `CLASS_NAMES_PATH`, comment naming repo, path,
      commit and licence.
- [ ] `src/paper_vocab.py`: `load_paper_vocabulary(path=PAPER_VOCAB_PATH) -> list[dict]` (rows as read);
      `agreement_words(n=N_AGREEMENT_WORDS, seed=SEED, path=PAPER_VOCAB_PATH) -> list[str]`: pool = rows
      whose `list` not in `AGREEMENT_EXCLUDE_LISTS`, words sorted; raise `ValueError` if `n` > pool size or
      < 2; `idx = np.sort(np.random.default_rng(seed).choice(len(pool), size=n, replace=False))`; return the
      words at `idx` (sorted).
- [ ] Tests (on a tiny TSV written to `tmp_path`): excluded lists never returned; same seed → same list,
      other seed → different list; `n` too large raises; result sorted and distinct. One test on the real
      file: 1,561 rows, 1,289 in the pool, `agreement_words()` has 500 distinct words.
- [ ] Print the first 10 of the 500 words and the count per `list` into `## Notes`.

## Definition of done
- `agreement_words()` returns the same 500 words on every machine.
- `data/paper_vocabulary.tsv` matches the upstream file byte for byte.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -c "
from src.paper_vocab import agreement_words, load_paper_vocabulary
rows = load_paper_vocabulary(); w = agreement_words()
assert len(rows) == 1561 and len(w) == 500 == len(set(w)) and w == sorted(w) and w == agreement_words()
print('500 words ok:', w[:5])
" && curl -fsSL https://raw.githubusercontent.com/gjoelbye/vision-word-semantics/0651a533d6fe5cb19c007ce9fea9afb9822582ca/lexicon/vocabulary.tsv | cmp - data/paper_vocabulary.tsv && echo "byte-identical"
```

Expected: tests pass, `500 words ok: [...]`, `byte-identical`.

## Notes
