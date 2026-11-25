# W05 — fastText and character n-gram reference vectors (E0)
REPO: this · Depends: W02, W04 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, E0 "Text baseline" and "Form baseline" (SPEC lines 173-177).

Gives every later task its two reference spaces: aligned fastText vectors (the text-trained ceiling)
for the vocabulary words, and character 2- and 3-gram tf-idf vectors (what letter shapes alone give).
fastText needs a streamed partial download; n-grams are computed on the fly from the word lists.

## Before / After

| | Today | After this task |
|---|---|---|
| "What does a text model think is closest to `perro`?" | Nothing local | `load_space("fasttext", "es")` returns the covered Spanish words and their 300-d aligned vectors |
| Fetching fastText | A 2 to 6 GB file per language | The first 200,000 word lines per language, streamed (about 0.45 GB each), then the stream is closed |
| "How alike are `volcán` and `volcano` as letter strings?" | Only edit-distance similarity | `ngram_cosine(["volcán"], ["volcano"], fit_words)` from char 2-3-gram tf-idf |
| Rerun | — | No new download when `.downloads/fasttext/wiki.<l>.align.200k.vec` has 200,001 lines; identical caches |

**Unchanged on purpose:** `src/wordvec.py` (W04; imported, not edited), `data/vocab/`, `.gitignore`.

## Non-negotiables
- Never download a whole fastText file. Stream with `urllib.request.urlopen`, write the header line and
  the next 200,000 lines to `wiki.<l>.align.200k.vec.part`, close the connection, rename (ADR-WV05).
- Lookup: exact token first, else the lowercased token; the first occurrence in the file wins.
- n-gram vectors (ADR-WV06): `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))`, fit once on the
  union of the four vocabularies (`en, es, fr, ru`), words as listed (accents kept), not centered.
- Tests never download: they read a tiny `.vec` written into `tmp_path`.

## Context (anchors)
- SPEC.md :173-177.
- URLs and sizes: REFERENCE.md "External data" (en 5.69 GB, es 2.23, fr 2.61, ru 4.28; HTTP 200,
  `accept-ranges: bytes`, checked 2026-11-25). `.vec` format: first line `<count> <dim>`, then
  `<token> <300 floats>` per line, space separated.
- `src/config.py` — `DOWNLOAD_DIR` :40.
- `src/wordvec.py` (W04) — `save_space`, `load_space`, `vocab_words`; the `fasttext` cache holds the
  covered words in vocabulary order.
- `src/vocab.py` (W02) — `VOCAB_LANGS`.

## Files touched
- `src/textvec.py` — create (`FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-aligned/wiki.{lang}.align.vec"`,
  `FASTTEXT_DIR = DOWNLOAD_DIR / "fasttext"`, `FASTTEXT_LINES = 200_000`, `read_vec(path, limit=None)
  -> (list[str], np.ndarray)`, `lookup(words, tokens, vectors) -> (list[str], np.ndarray)`,
  `ngram_vectorizer(fit_words)`, `ngram_vectors(words, vectorizer)`, `ngram_cosine(a, b, vectorizer)`)
- `scripts/fetch_fasttext.py` — create (`--langs`; stream, then write `vocab_fasttext_<lang>.npz` via
  `save_space`; print coverage per language)
- `tests/test_textvec.py` — create

## Steps
- [ ] `read_vec`: skip the header, parse up to `limit` lines into float32; a malformed line raises with
      its line number.
- [ ] `lookup` as in Non-negotiables; returns the covered words in input order.
- [ ] n-gram functions; `ngram_cosine` returns a dense `(len(a), len(b))` array.
- [ ] `scripts/fetch_fasttext.py`: stream if the `.200k.vec` file is missing or short; then build the
      four caches; print `lang, vocabulary, covered, share`.
- [ ] Tests: `read_vec` on a 4-line file (values, dtype, `limit`); lookup prefers the exact token and
      falls back to lowercase (`Paris` vs `paris`), first occurrence wins; `ngram_cosine` of a word with
      itself is 1, `volcán`/`volcano` above `hormiga`/`ant`, Cyrillic vs Latin exactly 0 (negative case);
      the vectorizer uses `char_wb` with `(2, 3)`.
- [ ] Run the script (download takes minutes, depends on the line); record coverage in Notes.
- [ ] Hygiene: check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- Four `.200k.vec` files with 200,001 lines each in `.downloads/fasttext/`; four `vocab_fasttext_*.npz`.
- Coverage of each vocabulary printed and in Notes.
- n-gram functions tested; nothing downloaded in tests.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.fetch_fasttext && for l in en es fr ru; do test "$(wc -l < .downloads/fasttext/wiki.$l.align.200k.vec | tr -d ' ')" = 200001 || echo "wrong line count: $l"; done && .venv/bin/python - <<'EOF'
import numpy as np
from src.wordvec import load_space, vocab_words
for l in ("en", "es", "fr", "ru"):
    w, E = load_space("fasttext", l)
    share = len(w) / len(vocab_words(l))
    assert E.shape == (len(w), 300) and np.isfinite(E).all() and share >= 0.8, (l, share)
    print(l, len(w), "of", len(vocab_words(l)), f"{share:.3f}")
EOF
```

Expected: tests pass, no `wrong line count` line, four coverage lines each at least 0.8 (MUSE was built
from frequent words, so coverage should be high; a share under 0.8 means a lookup bug, not a finding).

## Notes
