# Intrinsic evaluation: WordSim-353 and Google analogies (SPEC A1, A2)

Status: **planned**, last priority (SPEC Part II priority 5: "A is the riskiest for the least payoff").
For the report only, not the presentation.
Written: 2026-11-25, from `main` at e30ecd4.

## Goal

Score the vision word vectors with the two standard intrinsic tests of Lecture 3, as SPEC
`## A. Vision word vectors against text word vectors` fixes them:

- **A1 Word similarity (English):** WordSim-353. Spearman correlation between human scores and the
  cosine of centered vision vectors, over pairs where both words are single tokens. Report the number of
  pairs used.
- **A2 Analogies (English):** Google analogy set, capital-country and plural sections, 3CosAdd with the
  three query words excluded, top-1 accuracy.
- Models: `dinov3_h`, `clip_b16`, `untrained_vitb`. Reference rows: fastText (ceiling), untrained ViT-B
  (floor), character n-gram vectors (form only).
- Output: SPEC names `results/<user>/core/intrinsic.csv` (`model, lang, test, n, score, p`). The
  word-vectors ledger writes A3 to its own `intrinsic_a3.csv` instead (its PLAN, Data contract). Proposed
  here: A1 and A2 go to `intrinsic_a12.csv` with the same columns, so neither ledger edits the other's file.

A3 (space comparison over four languages, Mantel test) is not in this plan. It is task W09 in
`.ledgers/word-vectors/` (its ADR-WV01 lists A1/A2 as "a separate plan by another agent": this one).

## Why not a ledger

Two small tests on a cache another ledger builds; about two scripts' worth of work, and it may be dropped.

## Dependencies

- **`.ledgers/word-vectors/` E0 (embedding cache)**, tasks W02 to W05, must be done first:
  - W02: English vocabulary `data/vocab/en.tsv` (7,783 words, the union of MUSE targets).
  - W04: cache `results/<user>/embeddings/vocab_<model>_en.npz` (`words`, `emb` float32, uncentered).
  - W05: fastText reference `vocab_fasttext_en.npz` (first 200,000 lines of `wiki.en.align.vec`).
  - The n-gram form baseline is `src/textvec` (tf-idf, built on the fly, not centered; ADR-WV06).
  - Centering: over the whole English vocabulary, then unit-normalize (word-vectors "Method summary").
  This plan only embeds the WordSim-353 and analogy words that are missing from `data/vocab/en.tsv`
  (step 3), with the same rendering and the same centering vocabulary.
- **`.ledgers/word-vectors/` W09 (A3)**: separate output file; reuse its loaders (`src/wordvec.load_space`),
  do not change them.
- No dependency on `.ledgers/qwen-lora/`, `.ledgers/vlm-completion/` or `.ledgers/zeroshot-layers/`.

## Download sources (checked 2026-11-25 with `curl -sI`, headers only, nothing downloaded)

WordSim-353:

| URL | status | size | licence |
|---|---|---|---|
| `https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip` | 200, `application/zip` | 23,257 bytes | not in headers; the page below should state terms |
| `https://gabrilovich.com/resources/data/wordsim353/wordsim353.html` | 200, `text/html` | 12,182 bytes | read this page before use |
| `http://www.cs.technion.ac.il/~gabr/resources/data/wordsim353/wordsim353.zip` (original host) | no response, timed out after 20 s | | |
| `https://www.cs.technion.ac.il/~gabr/resources/data/wordsim353/` | 404 | | |
| `https://raw.githubusercontent.com/piskvorky/gensim/develop/gensim/test/test_data/wordsim353.tsv` | 200 | 7,186 bytes | gensim repo, `COPYING` 26,530 bytes (LGPL-2.1 by size; not read) |
| `https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/master/data/word-sim/EN-WS-353-ALL.txt` | 200 | 7,405 bytes | repo has a `LICENSE` file (200; not read) |
| `http://alfonseca.org/pubs/ws353simrel.tar.gz` (similarity/relatedness split) | **redirects to an unrelated gambling site** | | **do not use** |

Google analogy set (`questions-words.txt`, 603,955 bytes at every mirror below, so very likely the same file):

| URL | status | size | licence |
|---|---|---|---|
| `http://download.tensorflow.org/data/questions-words.txt` | 200, `text/plain` | 603,955 | not in headers |
| `https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt` | 200 | 603,955 | repo `LICENSE` 11,358 bytes (Apache-2.0 by size; not read) |
| `https://raw.githubusercontent.com/piskvorky/gensim/develop/gensim/test/test_data/questions-words.txt` | 200 | 603,955 | gensim, LGPL-2.1 (as above) |
| `https://code.google.com/archive/p/word2vec/` (original project page, archive) | 200 | 2,438 | Apache-2.0 per the archive (not read) |

Proposed choice: WordSim-353 from `gabrilovich.com` (the author's own host), cross-checked against the
gensim copy; analogies from `tmikolov/word2vec` (the author's repo), cross-checked against the
TensorFlow copy. Both files are small; commit neither until the licence is read. Put them in
`data/intrinsic/` and add a fetch step, like the other downloads in `scripts/setup.sh`.

## Steps

- [ ] 1. Read the licence text of each chosen source (the `wordsim353.html` page, the word2vec
      `LICENSE`). Record it in this file. If WordSim-353 may not be redistributed, gitignore
      `data/intrinsic/` and fetch it in `scripts/setup.sh`.
- [ ] 2. Download both files into a new empty folder, check sizes against the table above and the
      sha256 of the two mirrors against each other.
- [ ] 3. Count coverage before writing any scoring code: how many WordSim-353 words and how many
      analogy words (sections below) are single tokens, and how many are already in the E0 English
      vocabulary. Words missing from E0 are rendered and embedded the same way (same font, size,
      centering over the English vocabulary). Fix the final word lists in SPEC A before any score is seen.
- [ ] 4. Pick the analogy sections. In the standard file these are headed `: capital-common-countries`,
      `: capital-world` (capital-country) and `: gram8-plural` (noun plurals). Confirm with
      `grep -n '^:' questions-words.txt`. Do not use `gram9-plural-verbs`.
- [ ] 5. `src/intrinsic.py` (new; word-vectors puts A3 in its own module): Spearman over pairs (A1); 3CosAdd with the three query words excluded,
      top-1 accuracy, candidates = the full English vocabulary used (A2). Tests on synthetic vectors
      (a planted analogy must be found; identical rankings give rho = 1).
- [ ] 6. `scripts/run_intrinsic.py`: reads the E0 cache, writes the A1 and A2 rows of `intrinsic_a12.csv`
      for the three models and the three reference rows. p for A1 from a permutation of the human scores
      (1,000), for A2 a binomial test against the candidate-set chance level.
- [ ] 7. Add a short section to `FINDINGS.md` and a table to the results page.

## Commands

```bash
# step 2 (only after step 1)
mkdir -p data/intrinsic
curl -fsS -o data/intrinsic/wordsim353.zip https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip
curl -fsS -o data/intrinsic/questions-words.txt https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
grep -n '^:' data/intrinsic/questions-words.txt
# step 6
.venv/bin/python -m pytest -q tests/test_intrinsic.py
.venv/bin/python -m scripts.run_intrinsic
```

## Outputs

- `data/intrinsic/` (two small files; committed or gitignored according to step 1)
- `src/intrinsic.py`, `scripts/run_intrinsic.py`, `tests/test_intrinsic.py`
- rows `test = ws353` and `test = analogy_capital`, `analogy_plural` in `results/<user>/core/intrinsic_a12.csv`

## Verification

```bash
.venv/bin/python -m pytest -q tests/test_intrinsic.py
.venv/bin/python -c "import pandas as pd; from src.config import CORE_DIR; d=pd.read_csv(CORE_DIR/'intrinsic_a12.csv'); print(d[d.test.str.startswith(('ws353','analogy'))].to_string())"
```

Expected: one row per (model or reference, test); every row has the same `n` within a test; the
fastText row of A1 is well above zero (published fastText scores on WordSim-353 are around 0.7; if it
is near zero the loader or tokenisation is broken).

## Risks

- Vision vectors may score near zero on WordSim-353 (SPEC risks: the paper found synonyms weak). That is
  a result; report it. A3 and Part B do not depend on it.
- Coverage: many WordSim-353 words are abstract or two words ("Maradona", "stock market"). The `n` may
  be small. Report it next to every score.
- Capital-country analogies need city and country names rendered as images; most are proper nouns that
  are rare as text in photos. Expect low scores and say why.
- Licence: WordSim-353 terms not yet read. Do not commit the file until they are.
- One of the old mirrors (`alfonseca.org`) now redirects to spam. Do not follow redirects blindly when
  fetching; pin the URLs above.
