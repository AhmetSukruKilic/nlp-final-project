# Handover

Date: 2026-11-21
Branch: `feature/vlm-layers` (Part V, not yet committed or merged). Before that: `main`. The work was done on `feature/core-word-photo` and merged through pull request 1 on
2026-11-20; start new work on a fresh branch off `main`.
Read in this order: `FINDINGS.md` (what we found), `SPEC.md` (method, and Part II = the plan), this file
(state and next steps). Results page: `site/index.html`.

## What changed today

The project was cut down from a large reproduction pipeline to one small test, then extended.

| step | what | where |
|---|---|---|
| 1 | Old pipeline (photo backgrounds, control images, synonym retrieval, radical control) frozen | `legacy/` |
| 2 | Core test: word image against the mean of 20 photos, 50 of the paper's 200 class names, 3 models, 3 minutes | `scripts/run_core.py` |
| 3 | Stability check on three random samples of names | `scripts/seed_check.py` |
| 4 | Seven languages: English, Spanish, French, Russian, Arabic, Japanese, Mandarin | `data/translations.tsv` |
| 5 | Spelling control for Spanish and French look-alikes | `src/spelling.py` |
| 6 | Nearest single photos per word | `scripts/nearest_photos.py` |
| 7 | Pictures drawn from word embeddings with a diffusion decoder, 8-concept pilot | `scripts/generate.py` |
| 8 | Interactive results page | `site/`, `scripts/build_site.py` |
| 9 | Findings written up; expansion planned | `FINDINGS.md`, `SPEC.md` Part II |
| 10 | (2026-11-21) Part V minimal version: one VLM, three routes, every layer, logit lens | `scripts/run_vlm.py` |

## Headline results

Rank-1 share, word image against photos, 50 concepts, chance 0.02:

| model | English | Spanish | French | Russian | Arabic | Japanese | Mandarin |
|---|---|---|---|---|---|---|---|
| DINOv3-H (images only) | 0.70 | 0.42 | 0.24 | 0.30 | 0.00 | 0.02 | 0.00 |
| CLIP-B/16 (English captions) | 0.90 | 0.24 | 0.22 | 0.06 | 0.02 | 0.02 | 0.02 |
| untrained ViT-B | 0.04 | 0.00 | 0.00 | 0.08 | 0.02 | 0.04 | 0.02 |

- The paper's claim reproduces for English and is stable across samples (0.70 to 0.72).
- DINOv3-H also reads Spanish and Russian words that share no spelling with English; CLIP-B/16 does not.
- Arabic, Japanese and Mandarin are at chance for every model.

## Part V, 2026-11-21

`Qwen/Qwen2.5-VL-3B-Instruct` loads on Apple Silicon (float32, 15 GB) and exposes all 37 states. Code:
`src/vlm.py`, `scripts/run_vlm.py`, `tests/test_vlm.py`; results page has a new section. Headline: inside
this model the image of a word, the typed word and photos meet, for Mandarin as well as English (word
image → photos 0.90 and 0.84 at the last token). Averaged over tokens they agree by layer 12; at the
last token only from layer 28. Shown the image of a Mandarin word, the model reaches for the Mandarin
word, not the English one. Next for the presentation: slides (Part I, then V).

## Deadlines

- **Presentation: Friday 27 November 2026**, strictly 8 minutes, slides submitted beforehand.
- **Report: last day of revision week** (date not in the slides; check the course page).

## Plan (SPEC.md Part II)

Updated at the end of the day after reading lectures 8.1 to 10.3. Proposed priority, to be confirmed by
the team: **Part V first** (one vision-language model: the word as text, as pixels, and the thing as a
photo, layer by layer; the instructor's own suggestion), minimal version for the presentation. E0 and A
to D move to the report. Next concrete step: smoke test that `Qwen/Qwen2.5-VL-3B-Instruct` loads here
and returns every layer's hidden state.


Treat the vision model as a word-embedding model and test it with the course's tools.

| part | what | status |
|---|---|---|
| V | One VLM, three routes (text, pixels, photo), per-layer retrieval, logit lens, Mandarin question | **minimal version done 2026-11-21** (`FINDINGS.md` section 7); route agreement on 500 words left for the report |
| E0 | Vocabulary from MUSE dictionaries (es, fr, ru to en), word frequencies, one cached embedding per word | planned, for the report |
| A | Vision word vectors against fastText: WordSim-353, analogies, space comparison with spelling controlled | planned |
| B | Translation without text: nearest neighbour and learned linear map, against a spelling-only translator | planned |
| C | Classify photos from a written label in four languages, against normal CLIP zero-shot | planned |
| D | Logistic regression on what predicts a hit; layer-by-layer curve | planned |

Order: V first (does not need E0). For A to D: E0 first (about 40 minutes of compute), then A + D1, B,
C + D2 can go in parallel, one person each.

## Proposed idea (2026-11-25, not agreed by the team): does DINOv3 read the languages written on things?

DINOv3-H hits 15 of 50 Russian words (`ranks.csv`), and five of them look like no English or
European form: муха (fly), носок (sock), кроватка (crib), ванна (bathtub), стиральная машина (washer).
Chance predicts under one. Spanish words that do not look like English still hit 0.30, French only
0.09 (`spelling.csv`). Hypothesis: the model learned word–object links from text printed in its
training photos (labels, packaging, signs), so it reads each language roughly as often as that
language is written on the objects. That fits the paper's "from images alone" but reads its
"word meaning" as co-occurrence, which would also explain its weak synonym score (6%).

Proposed first step: **nearest-photo check.** Run multilingual OCR on the photos that
`scripts/nearest_photos.py` puts nearest each word image (needs the ImageNet photos locally). If the
nearest photos for муха or носок contain written Russian or the word itself, that is direct evidence of a
text shortcut. If they are clean photos of a fly or a sock, the association story weakens. Either way it
is a slide. Spot-check OCR by hand; Cyrillic and Arabic OCR on photos is unreliable.

Later, if it holds: OCR over all ImageNet train photos per concept to get a "written exposure" score per
word and language, then logistic regression of hits on it (Part D), controlling for word length and
spelling similarity. Caveats: DINOv3 is trained on LVD-1689M (private, Instagram), not ImageNet, so this
is a proxy and gives correlation, not proof; n = 50 is thin, so check the Russian/French intervals first.
Check the paper's discussion section for text-in-photos before claiming anything new.

## Open items before relying on the results

- [ ] Native readers review `data/translations.tsv` (all six languages were translated by one person).
- [x] Merge pull request 1 (done 2026-11-20; the translations below were still unreviewed at merge).
- [ ] `scripts/setup.sh` was rewritten; run it once end to end on a fresh clone.
- [ ] Full 50-concept run of `scripts/generate.py` (about 45 minutes) if the pictures are wanted beyond the pilot.
- [ ] Team confirms the priority order in SPEC Part II and who takes which part.
- [ ] Course overlap: the NLP rules forbid reusing another course's project. Do not submit this work to
      ELEC4542 as well without written permission from both instructors (proposed split in SPEC Part II).
- [ ] Verify the papers named in the VLM idea note before citing any of them.
- [ ] Sign up for a presentation slot when the sheet is released.
- [ ] Find download sources for WordSim-353 and the Google analogy set (not checked yet).

## Things that are easy to get wrong

- Compare words against **photos** for claims about meaning. Word against English word is contaminated
  by spelling: the untrained model matches 24% of French words to their English look-alikes.
- Scores here are not comparable with the paper's tables: we rank among 50 candidates, the paper among
  1,000, and we use one plain rendering per word.
- Centering matters: each set of vectors has its own mean removed before cosine. Without it DINOv3-H
  drops from 0.70 to 0.48 on English.
- ImageNet photos are not committed and must not be: `data/photos/*/`, `results/*/core/nearest/` and the
  single generated images are gitignored. The results page shows no ImageNet photos.
- `legacy/` does not run from where it is; use branch `feature/reproduction-pipeline`. Its commit
  history is on `main` too, because the merged branch was cut from it.
- `results/<user>/figures/` and `results/<user>/metrics/` from the old pipeline are untracked local files.

## Run

```bash
bash scripts/setup.sh
.venv/bin/python -m scripts.run_core        # 3.5 minutes
.venv/bin/python -m scripts.build_site
```

Downloads on first use: ImageNet validation parquet 700 MB, DINOv3-H 3.4 GB, CLIP-B 0.6 GB; the diffusion
decoder for `scripts/generate.py` another 6.4 GB.
