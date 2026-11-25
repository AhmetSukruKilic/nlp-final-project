# Vision word vectors as a word-embedding model — PLAN (Architecture)

Written once. Amend only via a new `DECISIONS.md` ADR-WV entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

Part I showed that DINOv3-H, trained on images only, puts a rendered Spanish, French or Russian word
near photos of the thing. This initiative treats the three Part I models as accidental word-embedding
models over a public vocabulary of about 3,000 words per language (SPEC Part II, E0), and asks the
course's questions of them: can they translate words they were never taught, with no training (B1) and
with a learned linear map (B2); which words do they translate, and does frequency matter once spelling is
accounted for (D1); and does their word space look like a text word space once form is controlled (A3).
When it ships, `results/<user>/core/` holds `translation.csv`, `translation_examples.csv`,
`why_regression.csv` and `intrinsic_a3.csv`, each with its form-only baseline next to it, and the
results page and `FINDINGS.md` have one section on it.

## The invariant this initiative must not weaken

> No claim that a vision model translates or reads meaning is made without the form-only translator and
> the spelling-similarity split beside it, and no method detail is decided after its numbers were seen.

SPEC B already says a claim of translation rests on the "below 0.5" rows only (and on all Russian rows).
Every open method detail is written into `SPEC.md` by W01 before W07–W09 produce numbers (ADR-WV13).
Part I code and outputs stay byte-for-byte the same: `scripts/run_core.py` is not touched, and the one
edit to `src/render.py` (W03) is pinned by a byte-identity check on every Part I word image.

## Topology

```
 dl.fbaipublicfiles.com/arrival/dictionaries      dl.fbaipublicfiles.com/fasttext/vectors-aligned
   │ W02 src/vocab.fetch_muse  (FROZEN, shared)       │ W05 stream first 200,000 lines per language
   ▼                                                  ▼
 .downloads/muse/{l}-en.0-5000.txt ...          .downloads/fasttext/wiki.{l}.align.200k.vec   (gitignored)
 .downloads/muse/en-{l}.txt  ◄── also read by zeroshot-layers C and qwen-lora Q05
   │ W02 scripts/build_vocab
   ▼
 data/vocab/{en,es,fr,ru}.tsv, data/vocab/pairs_{es,fr,ru}.tsv                 (committed, small)
   │ W04 scripts/embed_vocab (render_words + load_encoder; DINOv3-H about 40 min)      │
   ▼                                                                                   ▼
 results/<user>/embeddings/vocab_{dinov3_h,clip_b16,untrained_vitb}_{lang}.npz   vocab_fasttext_{lang}.npz
   └──────────────────────────┬─────────────────────────────────────────────────────────┘
                              ▼  src/wordvec.load_space  +  src/textvec n-gram tf-idf (on the fly)
        W07 run_translation (B1, B2)     W08 run_why (D1)       W09 run_space_compare (A3)
        translation.csv, _examples.csv   why_regression.csv     intrinsic_a3.csv
                              └──────────────► W10 FINDINGS.md section + results page section
```

No model is trained (B2 fits two linear maps, D1 a logistic regression; SPEC line 400: "No training of
any neural network"). Everything after W04 and W05 runs from the caches in minutes.

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| ADR-WV01 | Scope of this ledger | E0, B1, B2, D1, plus A3 (ADR-WV11); A1/A2, C, D2 elsewhere; B3 to Backlog | B3 needs the 200-class photo means that zeroshot-layers C builds |
| ADR-WV02 | MUSE access (FROZEN contract) | `src/vocab.py`: `muse_path`, `fetch_muse`, `load_muse(src, tgt="en", split="train", root=MUSE_DIR)`; files in `.downloads/muse/` | One shared, idempotent downloader for three ledgers |
| ADR-WV03 | Vocabulary details (proposed) | Filter per pair; English vocab = union over es, fr, ru; similarity = max over targets; pairs committed as `data/vocab/pairs_<l>.tsv` | Matches SPEC's "about 15,000 images"; B needs pairs without the download |
| ADR-WV04 | Embedding cache | `vocab_<model>_<lang>.npz` (`words`, `emb` float32, uncentered); `scripts/build_vocab` (no model) split from `scripts/embed_vocab` (models) | Dictionaries usable by others before the 40-minute run |
| ADR-WV05 | fastText | Stream the first 200,000 word lines into `.downloads/fasttext/`; cache only vocabulary words | Files are 2.2 to 5.7 GB; SPEC reads 200,000 lines |
| ADR-WV06 | Form baseline (proposed) | `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))` fit on the union of the four vocabularies; not centered | SPEC's "character 2-gram and 3-gram tf-idf"; centering a sparse form vector has no meaning |
| ADR-WV07 | B evaluation set (proposed) | Test-split source words covered by fastText; candidates = whole English vocabulary for every method | Every row in `translation.csv` scores the same queries |
| ADR-WV08 | B2 details (proposed) | Center, unit-normalize, fit; Procrustes by SVD; ridge with alpha by 5-fold CV on train pairs; one pair per source word; nested seeded subsets; vision models only | Standard BLI practice; no test word touches fitting |
| ADR-WV09 | New packages | `wordfreq>=3.1`, `scikit-learn>=1.4` in `requirements.txt` (W02 adds both) | SPEC names wordfreq; sklearn gives tf-idf, logistic regression, AUC |
| ADR-WV10 | D1 details (proposed) | Outcome = B1 rank 1 over all 3,000 kept words; L2 logistic C=1; constant features dropped; 1,000 bootstrap refits; 5-fold stratified AUC | Russian spelling features are constant 0 by construction |
| ADR-WV11 | A3 here (proposed) | Fold A3 in as `src/space_compare.py` + `scripts/run_space_compare.py`, writing `intrinsic_a3.csv` (columns of `intrinsic.csv`) | Reuses E0 entirely; a separate file avoids two scripts overwriting one CSV |
| ADR-WV12 | Intervals in B (proposed) | Extra `ci_low, ci_high` columns on `p_at_1` in `translation.csv`, bootstrap over source words | Project convention since V+5 |
| ADR-WV13 | Fixed before seen | W01 writes every detail above into SPEC Part II before W07–W09 run | Project rule (`REFERENCE.md` Conventions) |
| ADR-WV14 | Shared files | No edits to `.gitignore` or `scripts/setup.sh`; tasks editing `requirements.txt`, `SPEC.md`, `FINDINGS.md`, `HANDOVER.md`, `scripts/build_site.py`, `site/` never run in parallel with qwen-lora tasks on the same file | Fewer merge conflicts across ledgers |

## FROZEN contract: what E0 (W02) provides to other ledgers

`.ledgers/zeroshot-layers/` task C needs the MUSE dictionaries. This interface is frozen once W02 is
merged; changing it needs a superseding ADR here and a matching update in that ledger.

- **Module:** `src/vocab.py` (created by W02).
- **Constants:** `MUSE_DIR = DOWNLOAD_DIR / "muse"` (that is, `.downloads/muse/`, gitignored);
  `MUSE_URL = "https://dl.fbaipublicfiles.com/arrival/dictionaries/{src}-{tgt}{suffix}.txt"`;
  `MUSE_SPLITS = {"full": "", "train": ".0-5000", "test": ".5000-6500"}`.
- **`muse_path(src: str, tgt: str = "en", split: str = "train", root: Path = MUSE_DIR) -> Path`** —
  `root / f"{src}-{tgt}{MUSE_SPLITS[split]}.txt"`. Raises `ValueError` on an unknown split.
- **`fetch_muse(src, tgt="en", split="train", root=MUSE_DIR) -> Path`** — downloads only if the file is
  missing or empty; writes `<name>.part` then renames, so a concurrent reader never sees half a file.
- **`load_muse(src, tgt="en", split="train", root=MUSE_DIR) -> dict[str, list[str]]`** — calls
  `fetch_muse`, then returns source word → targets in file order. Lines are split on any whitespace
  (space or tab); a line without exactly two fields is skipped; duplicate targets are dropped; no case
  change and no filtering (the E0 filter lives in `keep_pair`, not here).
- **Zeroshot-layers C calls** `load_muse("en", l, "full")` for `l` in `es, fr, ru`, which reads
  `.downloads/muse/en-{l}.txt`. Checked 2026-11-25: `en-es.txt` 1,891,373 bytes, `en-fr.txt` 1,857,759,
  `en-ru.txt` 1,231,068, all HTTP 200.
- **One command fetches everything:** `.venv/bin/python -m scripts.build_vocab --fetch-only` downloads
  the six `{l}-en` split files and the three `en-{l}` full files, and builds nothing.
- qwen-lora Q05 downloads `en-{es,ru,ar}.txt` into the same folder under the same names from the same
  URLs; whichever runs first wins, the other skips. Nothing else in `.downloads/muse/` is shared.

Also fixed for any reader (not frozen against superseding ADRs, but stable once W02/W04 merge):
`data/vocab/<l>.tsv` columns `word, split, zipf, length, spelling_similarity`; `data/vocab/pairs_<l>.tsv`
columns `source, target, split`; caches `results/<user>/embeddings/vocab_<model>_<lang>.npz` with
`words` (str array, `data/vocab/<lang>.tsv` order) and `emb` (float32, uncentered).

## Data contract

Committed: `data/vocab/{en,es,fr,ru}.tsv`, `data/vocab/pairs_{es,fr,ru}.tsv` (W02), and under
`results/<user>/core/`: `translation.csv`, `translation_examples.csv` (W07), `why_regression.csv` (W08),
`intrinsic_a3.csv` (W09).
Gitignored: `.downloads/muse/`, `.downloads/fasttext/`, `results/*/embeddings/vocab_*.npz`,
`results/*/logs/` (all already covered by `.gitignore` :15-17, :26-27).

Measured on 2026-11-25 from the six MUSE split files (small, fetched to a scratch folder): every
language has more than enough passing source words (es 4,846 train / 1,427 test; fr 4,852 / 1,436;
ru 4,743 / 1,400), so each keeps exactly 2,000 + 1,000; the English union is 7,783 words. Total images:
9,000 + 7,783 = 16,783 per model (SPEC said about 15,000). Identical spellings are common: in Spanish
569 of 2,000 train and 321 of 1,000 test source words list themselves as a target; in French 778 and
452; in Russian none.

## Method summary (details in DECISIONS.md, written into SPEC by W01)

- **Centering:** vision and fastText vectors are centered over their own language's whole vocabulary,
  then unit-normalized, before any cosine or map. n-gram tf-idf vectors are not centered (ADR-WV06).
- **B1:** for each source word, cosine against all English vocabulary vectors; rank of the best target.
- **B2:** Procrustes and ridge maps on n ∈ {250, 500, 1,000, 2,000} train pairs; scored on the B
  evaluation set. Baselines: fastText nearest neighbour, n-gram nearest neighbour, untrained ViT-B.
- **Metrics:** P@1, P@5, MRR; groups `all`, `spell_lt_0.5`, `spell_ge_0.5`, `freq_low`, `freq_mid`,
  `freq_high` (zipf terciles of the evaluation words, per language).
- **D1:** one L2 logistic regression per (vision model, language) on standardized `zipf`, `length`,
  `spelling_similarity`, `ngram_cosine`, `font_size`; bootstrap intervals and CV AUC.
- **A3:** 1,000 sampled words per language; Spearman between the model's and fastText's pairwise
  cosines, partial Spearman controlling for n-gram cosine and length difference; Mantel p over 1,000
  label permutations.

## Phasing / task clusters (see STATE.md ledger)

0. Method write-down (W01). Parallel with cluster 1.
1. E0 foundation (W02–W05). W02 first: it is the frozen contract other ledgers wait on.
2. Pure analysis code on synthetic data (W06). Parallel with cluster 1.
3. Runs from the caches (W07–W09). Parallel with each other.
4. Write-up (W10).

## Out of scope (post-initiative)

- A1 (WordSim-353) and A2 (analogies): a separate plan by another agent.
- C (zero-shot classification) and D2 (layers): `.ledgers/zeroshot-layers/`.
- B3 photo pivot: Backlog until zeroshot-layers has the 200-class photo means.
- Arabic, Japanese, Mandarin (SPEC line 151: A to D use en, es, fr, ru only).
- Translation directions other than es, fr, ru → en.
- Any new rendering protocol, fonts, or models; any neural network training.
- Reviewing or replacing `data/translations.tsv` (Part I's hand translations stay as they are).
- Committing fastText vectors or embedding caches.
