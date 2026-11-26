# Findings so far

Date: 2026-11-20. Branch: `main`. Method details: `SPEC.md`.
Interactive version: `site/index.html`.

**Scope (2026-11-26):** the question is how a model trained on **images only** can link written words to
their meaning. Everything about Qwen2.5-VL (the former Part V, V+1, V+3, the VLM row of V+4, the text path
of the cross-language comparison, and the planned LoRA fine-tune) is out of scope: Qwen was trained with
text, so it cannot answer that question. Those sections are kept in git history (`main` at ee533e0).

## Question

A vision model turns an image into a vector. Gjølbye et al. (2026, arXiv:2610.13252) claim that some
vision models trained on images only, with no text, have still learned what written words mean: the
image of the letters "tiger" ends up close to photos of tigers.

We test that claim and extend it to other languages. Each concept is shown to the model as

1. an image of the word, black on white, in each of seven languages
2. the average of 20 real photos of the thing

and we ask whether the model puts matching views closest together.

## Setup

- 50 names drawn at random (seed 0) from the paper's 200 curated ImageNet class names.
- 20 ImageNet validation photos per name.
- Languages: English, Spanish, French (Latin script), Russian (Cyrillic), Arabic, Japanese, Mandarin.
  Translations made by hand (`data/translations.tsv`).
- For each query (say the word image "hormiga"), the 50 candidates (say the 50 photo averages) are ranked
  by cosine similarity, after subtracting each set's own mean. A hit is the correct concept at rank 1.
  Guessing gives 1 in 50, which is 2%.
- Models: DINOv3-H (images only, the paper's claim), CLIP-B/16 (trained with English captions, the
  reference), an untrained ViT-B (the floor).
- Runtime: about 3.5 minutes on Apple Silicon.

## Results

### Word image against photos

Share of the 50 concepts matched at rank 1 (chance 0.02).

| model | English | Spanish | French | Russian | Arabic | Japanese | Mandarin |
|---|---|---|---|---|---|---|---|
| DINOv3-H | **0.70** | **0.42** | **0.24** | **0.30** | 0.00 | 0.02 | 0.00 |
| CLIP-B/16 | **0.90** | **0.24** | **0.22** | 0.06 | 0.02 | 0.02 | 0.02 |
| untrained ViT-B | 0.04 | 0.00 | 0.00 | 0.08 | 0.02 | 0.04 | 0.02 |

Bold: permutation p = 0.0001. CLIP Russian is p = 0.008 with 3 of 50 hits; CLIP Arabic is p = 0.045
with 1 of 50. Neither is corrected for the 21 tests in this table. Full numbers:
`results/<user>/core/metrics.csv`.

95% intervals (SPEC V+5, added 2026-11-21): bootstrap over the 50 concepts, 1,000 resamples, percentile
interval. The candidate set and the centering stay fixed, so the interval answers "how much would this
share move with another draw of 50 concepts", not "with other candidates". Columns `ci_low`, `ci_high`.

| model | English | Spanish | French | Russian |
|---|---|---|---|---|
| DINOv3-H | 0.58–0.82 | 0.30–0.56 | 0.12–0.36 | 0.18–0.42 |
| CLIP-B/16 | 0.82–0.98 | 0.12–0.36 | 0.10–0.34 | 0.00–0.14 |
| untrained ViT-B | 0.00–0.10 | (0 of 50) | (0 of 50) | 0.02–0.16 |

- One concept is 2 points, so every interval is about ±0.12 wide. Differences under about 0.15 between
  two cells are not supported by these data.
- At 0 of 50 the bootstrap has no width (every resample is 0). The exact binomial upper bound for 0 of 50
  is 0.07; use that wording, not "0.00–0.00".
- Arabic, Japanese and Mandarin intervals all lie within 0.00–0.06: consistent with chance (0.02).
- Overlapping intervals are not a test of a difference. For claims of the form "DINOv3-H reads Spanish
  better than CLIP" (0.42 against 0.24, intervals overlap slightly), the right test is a paired bootstrap
  of the difference over the same concepts. Done 2026-11-22, below.

Paired test, DINOv3-H minus CLIP-B/16 (`scripts/run_paired.py`, `paired.csv`). Same 50 concepts, so each
concept is a pair of hits. Interval: 95% paired bootstrap of the difference. p: exact McNemar on the
concepts where only one model is right. Holm: adjusted over the 13 comparisons fixed in advance (7
languages against photos, 6 against the English word image). Rows where neither model gets above 2 of 50
(Arabic, Japanese, Mandarin) are left out of this table; all have p = 1 or near it.

| comparison | DINOv3-H | CLIP | difference (95%) | only DINOv3 / only CLIP | p | Holm |
|---|---|---|---|---|---|---|
| English → photos | 0.70 | 0.90 | −0.20 (−0.34 to −0.04) | 3 / 13 | 0.021 | 0.21 |
| Spanish → photos | 0.42 | 0.24 | +0.18 (+0.08 to +0.32) | 10 / 1 | 0.012 | 0.13 |
| French → photos | 0.24 | 0.22 | +0.02 (−0.08 to +0.12) | 4 / 3 | 1.0 | 1.0 |
| Russian → photos | 0.30 | 0.06 | +0.24 (+0.10 to +0.40) | 15 / 3 | 0.008 | 0.09 |
| Spanish → English word | 0.44 | 0.38 | +0.06 (−0.10 to +0.22) | 9 / 6 | 0.61 | 1.0 |
| French → English word | 0.30 | 0.36 | −0.06 (−0.20 to +0.06) | 4 / 7 | 0.55 | 1.0 |
| Russian → English word | 0.30 | 0.08 | +0.22 (+0.08 to +0.36) | 12 / 1 | 0.003 | 0.044 |

- Each test on its own: CLIP reads English better, and DINOv3-H reads Spanish and Russian better (word
  image against photos). French is a tie.
- After Holm over all 13, only Russian against the English word image stays under 0.05. Spanish (0.13),
  Russian against photos (0.09) and English (0.21) do not. Wording for the slides: "DINOv3-H is ahead on
  Spanish and Russian, CLIP on English; with 50 concepts only the Russian difference survives correction
  for 13 comparisons".

### 1. English words land on their photos

DINOv3-H, which never saw text labels, matches 35 of 50 written English words to the right photos.
CLIP matches 45 of 50. The untrained model matches 2 of 50, which is chance. This reproduces the
direction of the paper's Table 2 (DINOv3-H 0.645 and CLIP 0.855 top-10 among 1,000 classes; untrained
0.005).

The result does not depend on which 50 names are drawn (`results/<user>/core/seed_check.csv`):

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| DINOv3-H | 0.70 | 0.72 | 0.72 |
| CLIP-B/16 | 0.90 | 0.88 | 0.90 |
| untrained ViT-B | 0.04 | 0.02 | 0.00 |

It also holds for single photos instead of class averages: the nearest of all 1,000 photos is of the
right class for 66% of English words in DINOv3-H and 80% in CLIP (`scripts/nearest_photos.py`).

### 2. The image-only model reads Spanish, French and Russian; CLIP mostly does not

Many Spanish and French words are spelled like the English name (bikini, burrito, volcán). A model could
match those by shape alone. So we split Spanish and French words by spelling similarity to the English
name (1 minus edit distance over length, accents removed; "looks like English" is 0.5 or more).

Rank 1 share against photos:

| model | language | looks like English | does not |
|---|---|---|---|
| DINOv3-H | Spanish | 0.77 (of 13) | **0.30** (of 37) |
| DINOv3-H | French | 0.60 (of 15) | 0.09 (of 35) |
| CLIP-B/16 | Spanish | 0.77 (of 13) | 0.05 (of 37) |
| CLIP-B/16 | French | 0.60 (of 15) | 0.06 (of 35) |

- CLIP's Spanish and French scores come almost entirely from words spelled like English.
- DINOv3-H matches Spanish words that share nothing with English: hormiga (ant), mosca (fly), cerdo
  (pig), calcetín (sock), lavadora (washer), cuna (crib), martillo (hammer), bañera (bathtub).
- Russian is a different alphabet, so spelling overlap with English is not available. DINOv3-H still
  matches 15 of 50, including native words: ванна (bathtub), муха (fly), носок (sock), кроватка (crib),
  стиральная машина (washer). CLIP matches 3.

So the model that was never given text reads more languages than the model trained on captions. That
fits CLIP-B/16 having been trained on mostly English captions, while DINOv3 was trained on web photos
from many countries.

### 3. Arabic, Japanese and Mandarin are at chance

No model matches Arabic, Japanese or Mandarin words to photos above chance. For Mandarin and Japanese
the correct concept sits at a median rank of 22 to 30 out of 50, which is what guessing gives.

### 4. Word image against the English word image: spelling leaks in

We also ranked each translated word against the 50 English word images. This comparison is not clean:
the untrained model matches 24% of French and 12% of Spanish words to their English name, all of them
look-alikes, because similar spellings are similar pictures. Against photos the untrained model stays at
chance. Use the photo comparison for claims about meaning. Numbers: `metrics.csv`, pairs ending `_en`,
and `spelling_split.csv`.

### 5. English words DINOv3-H misses

DINOv3-H fails on some English words that CLIP gets: limo (rank 37), robin (34), liner (34), hay (30),
acorn (25), hare (23). Per-word ranks: `results/<user>/core/ranks.csv`. Not yet analysed.

### 6. Pictures drawn from word embeddings (pilot, 8 concepts)

`scripts/generate.py` turns a word-image embedding into a picture. The decoder is Stable unCLIP small,
used as is. A linear map, fitted on 4,750 photos from the 950 ImageNet classes outside our 50, carries
DINOv3-H embeddings into the decoder's space; it never sees a word image or a tested class. An
independent ImageNet classifier (ConvNeXt-Tiny) then labels each drawn picture among all 1,000 classes.

Sheet: `results/<user>/core/generated_dinov3_h_subset.jpg`. Green frame = right class in the
classifier's top 5 of 1,000.

| drawn from | right class in top 5 of 1,000 | right class is best of our 50 |
|---|---|---|
| photos of the thing (best case) | 7 of 8 | 7 of 8 |
| English word image | 2 of 8 | 4 of 8 |
| Spanish word image | 3 of 8 | 2 of 8 |
| Russian word image | 1 of 8 | 2 of 8 |
| Mandarin word image | 0 of 8 | 0 of 8 |

Chance is 0.5% for top 5 of 1,000 and 2% for best of 50.

- The pipeline works: fed real photo embeddings it redraws the right thing 7 times out of 8.
- Some word images decode to the thing they name: "sock" gives a foot in a sock, "pig" a pig-like
  animal, "library" and "biblioteca" and "библиотека" all give bookshelves, "hormiga" gives an insect.
- Mandarin words decode to unrelated pictures, matching the retrieval result.
- This is 8 hand-picked concepts and one random seed per picture. It illustrates the retrieval result
  and is not evidence on its own: a decoder fills in plausible detail, and the picture shows the word
  vector after its language's mean was removed and its length rescaled. The full 50-concept run (about
  45 minutes) has not been done.

### 7. The results do not hang on the font (SPEC V+4)

Word image → photos again, with each word drawn in 4 styles (sans, the Part I font; serif; bold;
handwriting: Caveat for Latin and Cyrillic, Ma Shan Zheng for Mandarin) and 2 size rules (each
language's Part I size, or one 64 px size for all). All three Part I models. `rendering.csv`,
`rendering.png`, `rendering_examples.png`, `scripts/run_rendering.py`. The sans, language-size cells
reproduce Part I exactly.

| model | English | Spanish | Russian | Mandarin |
|---|---|---|---|---|
| DINOv3-H | 0.66–0.70 | 0.42–0.48 | 0.22–0.32 | 0.00–0.04 |
| CLIP-B/16 | 0.88–0.94 | 0.22–0.24 | 0.00–0.08 | 0.00–0.06 |
| untrained ViT-B | 0.02–0.04 | 0.00–0.04 | 0.00–0.08 | 0.00–0.10 |

Lowest to highest rank-1 share over the 8 renderings (chance 0.02).

- No font or size changes the story: most cells move by 0.06 or less across the 8 renderings.
- Handwriting costs little: DINOv3-H still matches 0.68 of English and 0.42 to 0.48 of Spanish words
  written in Caveat.
- Mandarin stays at chance in every model in every font and at 64 px as well as 96 px, so its failure is
  not an artefact of one font or of the larger Han size.
- Limits: one font per style; Caveat is drawn smaller than the others at the same pixel size.

### 8. Same concept, seven languages: DINOv3-H and the pictures drawn from it (SPEC X)

Does the image-only model put the seven language versions of one concept close together, and do pictures
drawn from its vectors agree across languages? Ledger `.ledgers/crosslang-cosine/`; files in
`results/k3ngi-b/core/`: `crosslang_embeddings.csv`, `crosslang_pictures.csv`,
`crosslang_label_agreement.csv`, `crosslang_picture_labels.csv`, `crosslang_*_lookalike.csv`,
`crosslang_flow.csv`.

- Method (SPEC X): the 50 Part I concepts, one word image per language. For each of the 21 language
  pairs, both directions, word i of language A is ranked among the 50 words of language B, each set
  centered on its own mean; a hit is the same concept at rank 1 (chance 0.02). Clean pairs share no
  letters (Russian, Arabic, Japanese, Mandarin with English); Latin pairs are en-es, en-fr, es-fr.
- Picture path: the DINOv3-H vector, a ridge map into Stable unCLIP's CLIP ViT-L/14 space (fitted on
  4,750 photos of the 950 untested ImageNet classes), one drawn picture per word (one seed), re-encoded by
  the decoder's CLIP and labelled among the 50 by ConvNeXt-Tiny.

DINOv3-H, word image of language A against word images of language B (`crosslang_embeddings.csv`):

| A → B | es | fr | ru | ar | ja | zh |
|---|---|---|---|---|---|---|
| en | 0.50 | 0.28 | 0.30 | 0.06 | 0.04 | 0.02 |

English–Spanish 0.50 [0.36–0.64], English–Russian 0.30 [0.18–0.42]; English–Japanese and
English–Mandarin are at chance (p 0.23 and 0.28). Arabic, Japanese and Mandarin stay at 0.00 to 0.06
against every language, except Mandarin→Japanese 0.14 (0.04 the other way), which comes from words
written with the same characters.

Mean rank-1 share per step (brackets: the mean of the rows' 95% intervals, not an interval for the mean;
`crosslang_flow.csv`):

| step | clean | Latin |
|---|---|---|
| DINOv3-H (Part I vector) | 0.10 [0.05–0.16] | 0.38 [0.25–0.51] |
| bridge (the vector unCLIP is given) | 0.11 [0.05–0.19] | 0.36 [0.23–0.49] |
| drawn picture, re-encoded | 0.07 [0.03–0.13] | 0.23 [0.12–0.34] |
| same ConvNeXt label (chance about 0.034) | 0.05 | 0.17 |
| untrained ViT-B (letter shapes only) | 0.02 [0.00–0.05] | 0.16 [0.07–0.27] |
| CLIP-B/16 (trained with English captions) | 0.05 [0.01–0.12] | 0.41 [0.27–0.55] |

- Russian is the case that is not spelling: it shares no letters with English, the untrained model
  matches 0.00 of English–Russian pairs, and DINOv3-H matches 0.30.
- Much of the Latin agreement is spelling. Look-alike split (spelling similarity at least 0.5;
  `crosslang_embeddings_lookalike.csv`, `crosslang_pictures_lookalike.csv`): for en-fr, DINOv3-H
  matches 0.73 of the 15 look-alike words (both directions) and 0.09 and 0.11 of the other 35; the
  untrained ViT-B matches 0.53 and 0.73 of the look-alikes too, and 0.06 and 0.03 of the others.
- The bridge keeps what DINOv3-H has (clean 0.10 to 0.11); the drawn pictures are lower (0.07), but with
  intervals this wide the drop cannot be told apart from no drop. Labels agree above chance in 6 of 21
  pairs, all among en/es/fr/ru (en-es 0.24 against chance 0.03); for the clean pairs only en-ru (0.14
  against 0.024, p 0.002).
- Pictures drawn from Arabic, Japanese and Mandarin words are mostly grey grids and textures, not objects
  (contact sheet `crosslang_pictures_dinov3_h.jpg`). ConvNeXt names the right class for 0.04, 0.02 and
  0.02 of them, against 0.40 for English and 0.78 for the photo means (`crosslang_picture_labels.csv`).
  The decoder works (photo means), so the picture shows what the word vector carries, and for these
  scripts it carries little.
- Answer: across languages, DINOv3-H groups the same concept only where Part I found reading (English,
  Spanish, French, Russian), partly beyond spelling (Russian). A picture generator fed its vectors draws
  only that; it does not add agreement the encoder lacks.
- Limits: one seed per picture; translations made by one person and not reviewed; Japanese katakana
  loanwords that sound like English (アコーディオン) are not caught by the spelling split; 50 concepts per
  pair and 8 or 6 rows per group.

## What this means

- An image-only model has linked the shapes of written words to the look of the objects they name.
  Nobody trained it to read. The paper's suggested cause, which neither they nor we have tested, is
  text that appears inside training photos (signs, packaging, captions burned into images).
- The language pattern fits that explanation: the link exists for English, Spanish, French and Russian
  and not for Arabic, Japanese or Mandarin. If reading comes from text seen in training photos, it
  should follow what was common in those photos. We have not measured how common each script is in
  DINOv3's training data, so this is a consistent story, not a tested one.
- "Trained with language" does not mean "reads more languages". CLIP-B/16 reads English far better than
  anything else.

## What this does not show

- Not language understanding. The test links one word's shape to one object's appearance.
- Not the paper's numbers. We rank among 50 candidates, the paper among 1,000; we use one plain
  rendering per word, the paper averages 96 photo backgrounds with a control image subtracted.
- Not that these models cannot represent Arabic, Japanese or Chinese text at all. We only tested the
  link to photos, with one font and one rendering.
- Not a fair comparison between languages. Translations were made by one person and not reviewed.
  Some names have no short everyday word in some languages (стиральная машина, 墨西哥卷饼, حوض استحمام),
  and long words are rendered smaller to fit. Some class names are culturally specific (burrito, bagel).
  Japanese and Mandarin share several words written identically (火山, 海岸, 注射器).
- 50 concepts per cell: one word is 2 points, and the split tables rest on 13 to 37 words.
- Not a significance test between the steps of section 8: its brackets are means of per-pair
  intervals, not intervals for the step means, and each picture is drawn with one seed.

## Next

- Have native readers review `data/translations.tsv`.
- Test whether hits follow word frequency, in English and in the other languages.
- Check whether Arabic, Japanese and Mandarin word images are distinguishable from each other at all in
  these models, to separate "cannot tell the words apart" from "tells them apart but has no meaning".
- Add a multilingual reference model (for example a multilingual or Chinese CLIP).
- Match rendering size across languages.

## Reproduce

```bash
bash scripts/setup.sh
.venv/bin/python -m scripts.run_core
.venv/bin/python -m scripts.seed_check
.venv/bin/python -m scripts.nearest_photos
.venv/bin/python -m scripts.build_site
.venv/bin/python -m scripts.generate --words ant fly castle lemon sock volcano pig library   # about 7 GB download
.venv/bin/python -m scripts.run_paired        # from ranks.csv, no model, seconds
.venv/bin/python -m scripts.run_rendering --models dinov3_h clip_b16 untrained_vitb   # section 7, needs run_core
.venv/bin/python -m scripts.run_crosslang_embed --sources partI   # section 8, seconds, from saved arrays
.venv/bin/python -m scripts.run_crosslang_pictures --stage bridge
.venv/bin/python -m scripts.run_crosslang_pictures --stage picture   # about 1 hour of unCLIP
```
