# Vision word vectors as a word-embedding model — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-11-25
(`main` at `e30ecd4`; 51 tests pass with `.venv/bin/python -m pytest -q tests`). If reality diverges,
trust the code and fix this file.

## What the project is

A course project (HKU NLP, report due last day of revision week). Part I: do image-only models put a
rendered word and photos of the thing close together, in 7 languages? DINOv3-H matches 35 of 50 English,
21 of 50 Spanish, 12 French and 15 Russian word images to the right photos; CLIP-B/16 45, 12, 11, 3
(`FINDINGS.md` "Word image against photos" and sections 1-5). Part II (SPEC lines 93-423) treats the
models as word-embedding models. This ledger does SPEC E0 (lines 155-180), B (201-223), D1 (246-251) and
A3 (190-194). Read those SPEC lines once; the decisions that fill their gaps are in `DECISIONS.md`.

Spelling is the confound everywhere: FINDINGS section 2 shows CLIP's Spanish and French scores come
almost all from words spelled like English, and section 4 shows the untrained model matches 24% of
French words to their English look-alike image. Every B and D1 number is read next to the form-only
translator and the spelling split.

## Machines

Owner's Mac, Apple Silicon (MPS; `src.embed.pick_device` :12). DINOv3-H runs about 7 images per second
(SPEC line 171), so the 16,783-image cache is about 40 minutes; CLIP-B/16 and untrained ViT-B are a few
minutes each. Model weights are already in the Hugging Face cache (Part I ran here). Anything over about
30 minutes runs in the background with a log under `results/<user>/logs/` (gitignored).

## Commands

```bash
bash scripts/setup.sh                                    # venv, fonts, ImageNet val, photos, tests (already done here)
.venv/bin/pip install -q -r requirements.txt             # after W02 adds wordfreq and scikit-learn
.venv/bin/python -m pytest -q tests                      # unit tests; 51 at ledger start; never run pytest on legacy/
.venv/bin/python -m scripts.build_vocab --fetch-only     # W02: MUSE files into .downloads/muse/, nothing else
.venv/bin/python -m scripts.build_vocab                  # W02: data/vocab/*.tsv (seconds)
.venv/bin/python -m scripts.embed_vocab                  # W04: vision caches (about 45 min, run in background)
.venv/bin/python -m scripts.fetch_fasttext               # W05: about 1.9 GB streamed, then fastText caches
.venv/bin/python -m scripts.run_translation              # W07: B1, B2 (minutes)
.venv/bin/python -m scripts.run_why                      # W08: D1 (minutes)
.venv/bin/python -m scripts.run_space_compare            # W09: A3 (minutes)
.venv/bin/python -m scripts.build_site                   # rebuild site/index.html
```

Results go to `results/<user>/` where `<user>` = `src.config.results_user()` (:15; git user.name,
lower-cased; the owner's is `ahmetsukrukilic`). Never hard-code that name in code; use `CORE_DIR` (:30)
and `EMBEDDINGS_DIR` (:31). In shell: `.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)"`.

## External data (checked 2026-11-25 with `curl -sI`, all HTTP 200)

| What | URL | Size |
|---|---|---|
| MUSE es/fr/ru → en, train | `https://dl.fbaipublicfiles.com/arrival/dictionaries/{l}-en.0-5000.txt` | 141,265 / 133,981 / 175,692 B |
| MUSE es/fr/ru → en, test | `…/{l}-en.5000-6500.txt` | 41,349 / 39,812 / 49,695 B |
| MUSE en → es/fr/ru, full (zeroshot-layers C) | `…/en-{l}.txt` | 1,891,373 / 1,857,759 / 1,231,068 B |
| fastText aligned | `https://dl.fbaipublicfiles.com/fasttext/vectors-aligned/wiki.{l}.align.vec` | en 5.69 GB, es 2.23, fr 2.61, ru 4.28; `accept-ranges: bytes` |
| wordfreq | PyPI `wordfreq` 3.1.1 | requires Python >=3.8,<4; `.venv` is 3.12.13 |

MUSE format (inspected): UTF-8, one `source target` pair per line, single space in the split files
(split on any whitespace to be safe), all lowercase, includes lowercased proper nouns (`бостон boston`).
Filter yield (measured on the split files): passing distinct source words es 4,846 train / 1,427 test,
fr 4,852 / 1,436, ru 4,743 / 1,400, so each language keeps exactly 2,000 + 1,000; train and test share
no source word; English union of targets 7,783. Source words listing themselves as a target: es 569
train / 321 test, fr 778 / 452, ru 0.

## Key code anchors

- `src/config.py`
  - `results_user` :15, `RESULTS_DIR` :29, `CORE_DIR` :30, `EMBEDDINGS_DIR` :31, `DATA_DIR` :12,
    `DOWNLOAD_DIR = ROOT / ".downloads"` :40.
  - `LANG_NAMES` :53, `FONTS` :58 (en, es, fr, ru all `NotoSans-Regular.ttf`), `FONT_SIZE` :62 (52 px
    for en, es, fr, ru), `IMG_SIZE` :47, `MAX_TEXT_WIDTH = 200` :48.
  - `N_BOOT = 1000` :65, `SEED = 0` :66, `BATCH_SIZE = 32` :67, `MODELS` :80 (`dinov3_h`, `clip_b16`,
    `untrained_vitb`). Widths: DINOv3-H+ 1280, CLIP-B/16 768, untrained ViT-B 768; fastText 300.
- `src/embed.py` — `load_encoder(model_key)` :68 returns an `Encoder`; `Encoder.__call__` :61 takes
  `(N,224,224,3) uint8`, returns `(N,D) float32`, class token before the final norm. The untrained model
  seeds itself with `SEED` (:42), so it is deterministic.
- `src/render.py` — `render_word(text, font_path, font_size)` :13 shrinks the font in 2 px steps
  (loop :19-25) until the text is at most 200 px wide; it does not return the final size (W03 adds
  `fit_font_size`). `render_words(words, lang)` :32 stacks one image per word: 150 KB each, so 16,783
  words at once would be 2.5 GB. Render in chunks.
- `src/spelling.py` — `plain` :8, `spelling_similarity(word, english)` :24 (1 − edit distance / longer
  length on accent-stripped letters; raises `ValueError` if either has no letter; Cyrillic vs Latin = 0.0).
- `src/compare.py` — `center` :8, `cross_cosine` :12, `correct_ranks` :27 (rank = 1 + number of
  candidates strictly more similar), `bootstrap_ci(values, n_boot, seed)` :45, `holm` :75.
- `scripts/run_core.py` — Part I; do not edit. The patterns to copy: cache save and word-order check
  :117-128, `COGNATE = 0.5` :39 and the spelling split :146-150, CSV writing with
  `float_format="%.4f"` :157.
- `scripts/build_site.py` — `vlm()` :44 is the pattern for a section loader (return `None` when the CSVs
  are missing); `main` :63 puts it into `data[...]`; `site/template.html` has one `<section class="panel">`
  per part (VLM panel at :202-211, hidden until data exists).
- `FINDINGS.md` — numbered result sections `### 1.` … `### 10.` (:90-339), then "What this means" :366,
  "What this does not show" :378, "Next" :391, "Reproduce" :400.
- `SPEC.md` — Part II status line :97-98; E0 :155-180; A :182-199; B :201-223; C :225-242 (C's MUSE use
  :230-231); D :244-259; "Order and split" :385-400 (new-code list :392-396); "Out of scope" :417-423.
- `tests/test_compare.py`, `tests/test_spelling.py` — the test style: small synthetic data with a known
  answer, one negative case.

## Files this ledger creates

`src/vocab.py`, `scripts/build_vocab.py`, `tests/test_vocab.py`, `data/vocab/*` (W02);
`tests/test_vocab_render.py` (W03); `src/wordvec.py`, `scripts/embed_vocab.py`, `tests/test_wordvec.py`
(W04); `src/textvec.py`, `scripts/fetch_fasttext.py`, `tests/test_textvec.py` (W05); `src/translate.py`,
`tests/test_translate.py` (W06); `scripts/run_translation.py` (W07); `src/why.py`, `scripts/run_why.py`,
`tests/test_why.py` (W08); `src/space_compare.py`, `scripts/run_space_compare.py`,
`tests/test_space_compare.py` (W09). Not created here: `src/intrinsic.py`, `scripts/run_intrinsic.py`
(A1/A2 plan), `src/zeroshot.py` (zeroshot-layers).

## Other ledgers in this repo

- `.ledgers/qwen-lora/` (ADR-QL, tasks Q01-Q14): LoRA fine-tune of the Part V VLM. Shares
  `.downloads/muse/` (Q05 writes `en-{es,ru,ar}.txt`) and several files (see STATE.md "Cross-ledger file
  conflicts"). Do not edit its files.
- `.ledgers/zeroshot-layers/` (ADR-ZL, tasks Z..): SPEC C and D2. Its C task imports `load_muse` from
  W02 (PLAN.md "FROZEN contract").

## Conventions

- **Fixed before seen.** Every method detail goes into `SPEC.md` before the run that produces its
  numbers (W01). A change after seeing results is a new ADR, never a silent edit.
- **Tests on synthetic data** with a known answer, one test file per `src/` module. Tests never download
  and never load a model; a test that needs `data/vocab/` or fonts skips when they are missing (see
  `tests/test_render.py` :7).
- **Determinism.** Seeds from `src.config.SEED`. Every script's CSV is identical on a second run (the
  verification commands check this with `cmp`).
- **Data hygiene**: no `*.npz`, `.downloads/`, fastText vectors, `.env` or caches committed; results only
  under your own `results/<user>/`; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged) before every commit. The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7).
- **Experiments** (`.claude/skills/verify-experiment/SKILL.md`) after any script that computes results;
  **write-ups** (`.claude/skills/verify-findings/SKILL.md`) after any number goes into prose.
- **Shared inputs** need team agreement: `data/paper_class_names.tsv`, `data/photos/manifest.json`,
  `N_CONCEPTS`/`SAMPLE_SEED` (README "Team rules"). This ledger does not touch them.
- **Git:** feature branch per task or cluster; merge into `main` only through a PR. Commit message
  `W{NN}: <title>`. No AI attribution lines in commits or PRs (owner rule).
- **Ledgers live in `.ledgers/<slug>/`**, not at the repo root as the `plan-initiative` skill's default
  says.
- Style: plain short sentences in docs; tables for numbers; CSV floats with `%.4f`; no marketing words.
