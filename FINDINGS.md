# Findings so far

Date: 2026-11-20. Branch: `feature/core-word-photo`. Method details: `SPEC.md`.
Interactive version: `site/index.html`.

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
```
