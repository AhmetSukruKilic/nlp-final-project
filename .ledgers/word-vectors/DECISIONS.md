# Vision word vectors as a word-embedding model — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix
`ADR-WV` to avoid collision with `ADR-QL` (`.ledgers/qwen-lora/`) and `ADR-ZL`
(`.ledgers/zeroshot-layers/`). Referenced back into `PLAN.md`.

Entries marked **Status: proposed, confirm with owner** fill a gap SPEC leaves open with the most
conservative option. They are listed in STATE.md "Open blockers". If the owner changes one, append a
superseding entry; do not edit the proposed one.

## ADR-WV01 — 2026-11-25 — Scope: E0, B1, B2, D1 and A3; B3 deferred

**Status:** accepted (A3 part: see ADR-WV11, proposed).

**Context:** SPEC Part II splits the work into E0, A, B, C, D, V. Three ledgers share it: this one,
`.ledgers/zeroshot-layers/` (C and D2, depends on E0's dictionaries), and a separate plan for A1/A2.
B3 (photo pivot) needs photo means for the paper's 200 classes; `data/photos/` holds only the 50 Part I
concepts, and zeroshot-layers C is the part that embeds 4,000 photos of the 200 classes.

**Decision:** This ledger builds E0 (SPEC lines 155-180), B1 and B2 (lines 201-223), D1 (lines 246-251)
and A3 (lines 190-194). B3 is a Backlog item, promoted when zeroshot-layers has written its 200-class
photo embeddings.

**Why not B3 now:** it would duplicate the 10-minute 4,000-photo embedding run that C owns, or create a
second cache of the same photos under another name.

**Consequences:** `translation.csv` has no `photo_pivot` rows until the Backlog item runs. SPEC calls B3
"small, optional", so B's "Done when" (line 222) is still met.

## ADR-WV02 — 2026-11-25 — One MUSE downloader, frozen interface in `src/vocab.py`

**Status:** accepted.

**Context:** Three consumers read MUSE: E0 needs `{es,fr,ru}-en` train and test splits (SPEC line 160);
zeroshot-layers C needs the `en-{l}` dictionary (SPEC line 231: "where the MUSE en-`l` dictionary has the
name"); qwen-lora Q05 downloads `en-{es,ru,ar}.txt` into `.downloads/muse/`. Options: (A) each ledger
downloads its own files with its own code; (B) one module with a stable interface, files in one shared
folder named exactly as on the server.

**Decision:** (B). `src/vocab.py` exports `MUSE_DIR`, `MUSE_URL`, `MUSE_SPLITS`, `muse_path`,
`fetch_muse`, `load_muse` with the signatures in PLAN.md "FROZEN contract". File names equal the server's
(`es-en.0-5000.txt`, `en-es.txt`), so qwen-lora Q05's files and ours never clash: same name means same
URL and same bytes. Downloads are atomic (`.part` then rename) and skipped when the file exists and is
non-empty. `load_muse` does no filtering.

**Why not (A):** two downloaders writing the same path race; a reader can see half a file.

**Consequences:** zeroshot-layers C imports `load_muse` and depends on W02 only. Changing a signature
after W02 merges needs a superseding ADR and a matching change in that ledger.

## ADR-WV03 — 2026-11-25 — Vocabulary construction details

**Status:** proposed, confirm with owner.

**Context:** SPEC lines 163-168 fix the filter and the columns but leave four gaps: (1) is the filter
applied to each pair or to each source word; (2) is the English vocabulary one shared set or one per
pair; (3) "spelling similarity to its closest English target" when a word has several; (4) where B finds
the pairs, since `data/vocab/<l>.tsv` has no target column.

**Decision:**
1. The filter (`keep_pair`) applies to each pair: both words `str.isalpha()`, no whitespace, 3 to 12
   characters, already equal to their lowercase form. A source word is kept if at least one of its
   pairs passes; only passing pairs are its targets. Per language and split, the first 2,000 (train) and
   1,000 (test) distinct source words in file order are kept.
2. One English vocabulary: the union of the targets of all kept source words of es, fr and ru, sorted.
   Every pair ranks against the same 7,783 candidates (measured 2026-11-25).
3. `spelling_similarity` = the maximum of `src.spelling.spelling_similarity(word, t)` over the word's
   targets. For `en.tsv` the column is empty and `split` is `target`.
4. Pairs are committed as `data/vocab/pairs_<l>.tsv` (`source, target, split`), one row per passing
   pair, in file order.

**Why not one English vocabulary per pair:** SPEC's own count ("about 15,000 images", line 170) only
works with a shared English set (9,000 source + 7,783 English); per-pair sets would be 4,286 + 4,146 +
3,503 = 11,935 English images (measured 2026-11-25), about 21,000 in all, and P@1 for different pairs
would be scored against candidate sets of different size.

**Consequences:** 16,783 images per model, not 15,000; DINOv3-H still about 40 minutes. The MUSE
dictionaries are CC BY-NC 4.0; the committed word lists are a small derived subset for a non-commercial
course project, credited in `scripts/build_vocab.py`'s docstring and in `FINDINGS.md` (W10).

## ADR-WV04 — 2026-11-25 — Embedding cache format and the build/embed split

**Status:** accepted.

**Context:** SPEC line 169 fixes the path and keys (`words`, `emb`). It does not say whether vectors are
stored centered, or whether the vocabulary and the embeddings come from one script.

**Decision:** `results/<user>/embeddings/vocab_<model>_<lang>.npz` holds `words` (the `data/vocab/
<lang>.tsv` order) and `emb` (float32, uncentered, class token before the final norm, as `src/embed.py`).
`scripts/build_vocab.py` builds the dictionaries and tables with no model; `scripts/embed_vocab.py`
renders and embeds. Centering happens at use time, over the whole vocabulary of the language (SPEC
line 172). `fasttext` uses the same format but holds only the covered words, in vocabulary order.

**Why not one script:** zeroshot-layers C needs the dictionaries, not the 40-minute embedding run.

**Consequences:** `src/wordvec.load_space` is the one reader; it checks the word order against the TSV.

## ADR-WV05 — 2026-11-25 — fastText: stream the first 200,000 lines

**Status:** accepted.

**Context:** SPEC lines 173-175: read only the first 200,000 lines of each `wiki.<l>.align.vec`. The
files are 5,685,446,378 (en), 2,227,283,009 (es), 2,605,241,176 (fr) and 4,284,700,660 (ru) bytes
(checked 2026-11-25, HTTP 200, `accept-ranges: bytes`).

**Decision:** `scripts/fetch_fasttext.py` streams each URL and stops after the header plus 200,000 word
lines, writing `.downloads/fasttext/wiki.<l>.align.200k.vec` (header kept verbatim, about 0.45 GB each,
about 1.9 GB total) through a `.part` file. Then it writes `vocab_fasttext_<lang>.npz` with the
vocabulary words found (exact match first, else the lowercased token; first occurrence wins).

**Why not download the full files:** 14.8 GB for 200,000 lines each.

**Consequences:** Coverage is reported per language; words outside it are handled by ADR-WV07.

## ADR-WV06 — 2026-11-25 — Form baseline: character 2- and 3-gram tf-idf

**Status:** proposed, confirm with owner.

**Context:** SPEC line 176: "character 2-gram and 3-gram tf-idf vectors of the spelled word, cosine
similarity". Open: word-boundary marks, accents, which corpus the idf comes from, and whether SPEC
line 172 ("every vector is centered") applies.

**Decision:** `sklearn.feature_extraction.text.TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))`
(word-boundary padding, so prefixes and suffixes count), on the word as listed (lowercase, accents kept:
`volcán` and `volcano` share `vo`, `ol`, `lc`, not `án`), fit once on the union of the four vocabularies.
Vectors are L2-normalized by tf-idf and not centered. Russian against English shares no n-grams, so the
form-only translator scores zero for Russian by construction.

**Why not center:** centering would give every pair of unrelated words a negative cosine driven by the
average n-gram profile; the baseline is meant to be "what letter shapes alone give".

**Consequences:** D1's `ngram_cosine` feature and A3's form covariate use the same vectors.

## ADR-WV07 — 2026-11-25 — B evaluation set and candidates

**Status:** proposed, confirm with owner.

**Context:** SPEC lines 204-210: candidates are all English vocabulary words; B2 is scored on test-split
words. Open: which words B1 and the baselines are scored on, and what fastText does with a word outside
its 200,000 lines.

**Decision:** Every method is scored on the same queries: test-split source words that are in the
source language's fastText cache and have at least one target in the English fastText cache. Candidates
are the whole English vocabulary for every method; for fastText, an uncovered candidate gets similarity
minus infinity. `n` in `translation.csv` is the same for every method within a pair and group.

**Why not each method on its own coverage:** P@1 values over different query sets cannot be compared,
and the ceiling would look higher by dropping hard words.

**Consequences:** `n` is a little under 1,000 per pair; the number dropped is printed and noted.

## ADR-WV08 — 2026-11-25 — B2 fitting details

**Status:** proposed, confirm with owner.

**Context:** SPEC lines 208-210 name Procrustes and ridge and the learning curve. Open: preprocessing,
ridge strength, what "n training pairs" counts, which subset, which models.

**Decision:** Vectors are centered over their language's vocabulary, then unit-normalized. Training
pairs: one per train-split source word, its first listed target; for n ∈ {250, 500, 1,000, 2,000} take
the first n of the 2,000 train source words in one `np.random.default_rng(SEED)` permutation, so the
subsets are nested. Procrustes: `W = U Vᵀ` from the SVD of `Xᵀ Y`. Ridge: closed form, alpha chosen by
5-fold CV (mean squared error, folds seeded with `SEED`) on the training pairs from
{0.01, 0.1, 1, 10, 100}. Mapped source vectors are unit-normalized before the cosine. B2 runs for the
three vision models only; fastText is already aligned and the n-gram baseline has no map.

**Why not tune alpha on test words:** that is fitting to the test set.

**Consequences:** `method` values: `nn` (n_train 0), `procrustes`, `ridge`; baseline rows are
`model = fasttext` or `ngram` with `method = nn`.

## ADR-WV09 — 2026-11-25 — New packages: wordfreq and scikit-learn

**Status:** accepted.

**Context:** Neither is installed (`.venv` checked 2026-11-25). SPEC line 166 names `wordfreq`
(PyPI 3.1.1, Python >=3.8,<4, checked). Tf-idf, L2 logistic regression, stratified folds and AUC could
be hand-written in numpy.

**Decision:** W02 adds `wordfreq>=3.1` and `scikit-learn>=1.4` to `requirements.txt` (one edit, so only
one task touches the file in this ledger).

**Why not numpy only:** hand-written logistic regression and AUC are where silent bugs hide; sklearn's
are the ones the course lectures use.

**Consequences:** W02 must not run in parallel with qwen-lora Q04, Q07 or Q13 (they edit
`requirements.txt`).

## ADR-WV10 — 2026-11-25 — D1 details

**Status:** proposed, confirm with owner.

**Context:** SPEC lines 246-251. Open: which words (B1 has no training, so all kept words are usable);
what to do with a feature that is constant (Russian `spelling_similarity` and `ngram_cosine` are 0 for
every word: Cyrillic shares no letters with English, `tests/test_spelling.py` :21); regularization
strength; where "rendered font size" comes from (`src/render.py` does not return it).

**Decision:** Outcome: B1 rank 1 (any target), recomputed over all 3,000 kept source words of the
language (train and test), with the full English vocabulary as candidates. Features: `zipf`, `length`,
`spelling_similarity`, `ngram_cosine` (max over targets), `font_size` (from the new
`src.render.fit_font_size`, W03); standardized; a feature with zero variance is dropped for that fit and
written with empty `coef`, `ci_low`, `ci_high`. `LogisticRegression(penalty="l2", C=1.0, max_iter=1000)`.
Intervals: 1,000 bootstrap resamples of words with refits, percentile 2.5/97.5; a resample with one
class only is redrawn. AUC: `StratifiedKFold(5, shuffle=True, random_state=SEED)`. A fit with fewer than
10 positives or 10 negatives is skipped and printed. Models: `dinov3_h`, `clip_b16`, `untrained_vitb`.

**Why not test words only:** 1,000 words with a few hundred positives give wide intervals for five
coefficients; B1 never sees the train split, so there is nothing to leak.

**Consequences:** `why_regression.csv` gets two extra columns, `n` and `n_pos`. `font_size` is close to
collinear with `length` (only words wider than 200 px shrink); the write-up says so.

## ADR-WV11 — 2026-11-25 — A3 folded into this ledger, own output file

**Status:** proposed, confirm with owner (and with the author of the A1/A2 plan).

**Context:** A3 (SPEC lines 190-194) uses only E0: vocabulary, vision caches, fastText, n-gram vectors.
SPEC line 197 puts A1, A2 and A3 into one `intrinsic.csv`, and SPEC line 393 names
`src/intrinsic.py` + `scripts/run_intrinsic.py`. A1/A2 are planned by another agent, who will likely
create exactly those files. Options: (A) leave A3 to the A1/A2 plan; (B) fold A3 in here with its own
module and output; (C) fold it in and write `intrinsic.csv` too.

**Decision:** (B). `src/space_compare.py` + `scripts/run_space_compare.py` write
`results/<user>/core/intrinsic_a3.csv` with the columns of `intrinsic.csv` (`model, lang, test, n,
score, p`). `test` is `space_spearman` or `space_partial`. Method: 1,000 words per language drawn with
`SEED` from the vocabulary words covered by fastText; vision vectors centered over the full vocabulary;
Spearman over all 499,500 word pairs between the model's cosines and fastText's; partial Spearman =
Pearson correlation of the rank-transformed cosines after regressing out (by least squares) the ranks of
n-gram cosine and of absolute length difference; Mantel p = one-sided share of 1,000 permutations of the
vision model's word labels with a score at least as high, plus one in numerator and denominator. Rows for
`dinov3_h`, `clip_b16`, `untrained_vitb` (both tests) and `ngram` (`space_spearman` only).

**Why not (C):** two scripts in two ledgers writing one CSV overwrite each other. The A1/A2 plan can
concatenate `intrinsic_a3.csv` into `intrinsic.csv` when it lands.

**Consequences:** A's "Done when" (line 199) is met only when both ledgers have run.

## ADR-WV12 — 2026-11-25 — Confidence intervals in translation.csv

**Status:** proposed, confirm with owner.

**Context:** SPEC line 219 lists the columns without intervals. Since V+5 every rank-1 share in the
project has a 95% bootstrap interval (`src/compare.bootstrap_ci`).

**Decision:** Add `ci_low, ci_high` for `p_at_1`, from `bootstrap_ci(hits, N_BOOT, SEED)` over the
query words of that row.

**Why not leave them out:** comparisons like "Procrustes beats nearest neighbour" need them
(`.claude/skills/verify-findings/SKILL.md` step 3).

**Consequences:** two extra columns after `mrr`.

## ADR-WV13 — 2026-11-25 — Method details go into SPEC before any run

**Status:** accepted.

**Context:** Project rule ("fixed before seen", see how V+1 to V+4 are written in SPEC lines 316-381).

**Decision:** W01 writes ADR-WV03 and WV05 to WV12, as confirmed by the owner, into SPEC Part II as
"Details fixed <date>, before the run" paragraphs under E0, A3, B and D1. W07, W08 and W09 depend on
W01.

**Consequences:** A proposed ADR the owner changes is superseded here first, then written into SPEC.

## ADR-WV14 — 2026-11-25 — Shared files across ledgers

**Status:** accepted.

**Context:** qwen-lora edits `requirements.txt` (Q04, Q07, Q13), `.gitignore` (Q04, Q06, Q07, Q08),
`scripts/setup.sh` (Q06), `SPEC.md` (Q01, Q14), `FINDINGS.md`, `HANDOVER.md`, `scripts/build_site.py`,
`site/template.html`, `site/index.html` (Q02 conditional, Q14). zeroshot-layers will edit some of the
same.

**Decision:** This ledger never edits `.gitignore` (the existing rules at `.gitignore` :15-17 and :26-27
already cover `.downloads/` and `results/*/embeddings/`) or `scripts/setup.sh` (downloads happen in
`scripts/build_vocab.py` and `scripts/fetch_fasttext.py` on first run). It never edits a qwen-lora
ledger file. Tasks that edit a shared file (W01, W02, W10) say so in their task file and in STATE.md
and must not run in parallel with the qwen-lora or zeroshot-layers task that edits the same file.

**Consequences:** `scripts/setup.sh` does not build the vocabulary; `REFERENCE.md` lists the commands.
