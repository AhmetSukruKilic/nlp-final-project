# Findings so far

Date: 2026-11-20. Branch: `main`. Method details: `SPEC.md`.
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

### 7. Inside one vision-language model (SPEC Part V, minimal version)

Model: `Qwen/Qwen2.5-VL-3B-Instruct` (36 blocks, width 2048), run on 2026-11-21. Same 50 concepts and
1,000 photos, in English, Spanish, Russian and Mandarin. Each concept enters by three routes through
one template that asks nothing:

```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n
<|vision_start|>[64 image tokens]<|vision_end|>{slot}<|im_end|>\n<|im_start|>assistant\n
```

| route | image | text slot |
|---|---|---|
| `pixels` | image of the written word | `.` |
| `text` | blank white image | the word |
| `photo` | a photo (hidden states averaged over the concept's 20) | `.` |

Two read-outs per layer, both fixed before any result was seen: `last` (hidden state at the final
template token, the SPEC's read-out) and `mean` (mean over all token positions). Layer 0 is the input to
the first block; for the `last` read-out it is the same vector for every input, so it has no score.
Rank-1 share among 50, each set centered on its own mean, chance 0.02:

`last` read-out:

| pair | language | layer 6 | 12 | 18 | 24 | 28 | 32 | 34 | 36 |
|---|---|---|---|---|---|---|---|---|---|
| word image → typed word | English | 0.44 | 0.62 | 0.46 | 0.52 | 0.82 | 0.88 | 0.98 | 0.96 |
| | Mandarin | 0.32 | 0.28 | 0.30 | 0.24 | 0.62 | 0.78 | 0.98 | 0.96 |
| word image → photos | English | 0.08 | 0.22 | 0.14 | 0.16 | 0.64 | 0.78 | 0.90 | 0.88 |
| | Spanish | 0.02 | 0.02 | 0.04 | 0.04 | 0.22 | 0.32 | 0.38 | 0.48 |
| | Russian | 0.00 | 0.10 | 0.04 | 0.18 | 0.40 | 0.48 | 0.44 | 0.50 |
| | Mandarin | 0.14 | 0.08 | 0.08 | 0.08 | 0.28 | 0.48 | 0.76 | 0.84 |
| typed word → photos | English | 0.10 | 0.14 | 0.16 | 0.28 | 0.44 | 0.70 | 0.80 | 0.78 |
| | Mandarin | 0.16 | 0.22 | 0.26 | 0.40 | 0.74 | 0.78 | 0.98 | 0.92 |
| Mandarin word image → English typed word | | 0.00 | 0.06 | 0.06 | 0.18 | 0.40 | 0.62 | 0.76 | 0.74 |

`mean` read-out:

| pair | language | layer 0 | 1 | 6 | 12 | 18 | 36 |
|---|---|---|---|---|---|---|---|
| word image → typed word | English | 0.14 | 0.88 | 0.96 | 1.00 | 1.00 | 1.00 |
| | Mandarin | 0.08 | 0.84 | 0.88 | 0.96 | 0.96 | 0.96 |
| word image → photos | English | 0.56 | 0.62 | 0.82 | 0.96 | 0.94 | 0.92 |
| | Spanish | 0.18 | 0.20 | 0.26 | 0.76 | 0.68 | 0.68 |
| | Russian | 0.10 | 0.08 | 0.26 | 0.72 | 0.66 | 0.68 |
| | Mandarin | 0.74 | 0.74 | 0.76 | 0.94 | 0.96 | 0.90 |
| typed word → photos | English | 0.02 | 0.24 | 0.44 | 0.94 | 0.96 | 0.88 |
| | Mandarin | 0.02 | 0.38 | 0.44 | 1.00 | 0.98 | 0.96 |
| Mandarin word image → English typed word | | 0.04 | 0.24 | 0.38 | 0.80 | 0.80 | 0.78 |

All rows: `results/<user>/core/vlm_layers.csv`; figure: `vlm_layers.png`.

95% bootstrap intervals for every layer are in the `ci_low`, `ci_high` columns and shaded in the figure
(same method as Part I). At layer 36, last token, word image → photos: English 0.78–0.96, Mandarin
0.74–0.94, Spanish 0.34–0.62, Russian 0.36–0.64. English and Mandarin cannot be told apart; both are
clearly above Spanish and Russian.

- **The three routes meet.** In this model the image of a word, the typed word and photos of the thing
  end up near each other. Word image → photos reaches 0.90 for English and 0.84 for Mandarin at the
  last token, 0.96 for both with the mean read-out.
- **Mandarin works here.** Every image-only and English-caption model in Part I was at chance on
  Mandarin (0.00 to 0.02). This model, trained on Chinese and English text, links the image of a
  Mandarin word to photos as well as it does for English.
- **Where they meet depends on where you read.** Averaged over all tokens, the routes agree by about
  layer 12 and stay flat. At the last template token nothing agrees until about layer 28, then it rises
  steeply. The information is in the sequence early and is moved to the position that writes the reply
  late.
- **The vision tower has already done part of the work.** At layer 0 with the mean read-out (the image
  tokens as they enter the language model, before any language-model block), English word images match
  photos at 0.56 and Mandarin at 0.74. Typed words match photos at chance there (0.02) and need about 12
  blocks.
- **Spanish and Russian are weaker** (0.48 to 0.78 for word image → photos), also for typed words
  (Spanish 0.50 to 0.72), so this is not only a reading problem.
- **Mandarin question** (logit lens at the last token, median rank over 50 concepts among 151,936
  tokens; `vlm_logit_lens.csv`, `vlm_logit_lens.png`): shown the image of a Mandarin word, the model
  reaches for the Mandarin word, not the English one. The Mandarin token is at median rank 4 by layer 34
  while the English token never gets past 449. Shown the image of an English word it is the mirror
  image: English at rank 1 at layer 34, Mandarin no better than 102. Nothing is readable before layer 31.
  We see no sign of an English intermediate step with this lens, and the lens cannot rule one out.
  The Mandarin word image meets the English typed word at 0.76 (layer 34, last token).

Limits of this part: one small model; the lens is biased to late layers; word image → typed word can be
passed by spelling alone, which is why the photo pairs carry the claim; the `mean` read-out includes the
input tokens themselves, so its early-layer scores partly reflect the inputs rather than processing;
route agreement (shared neighbours, CKA) on 500 words is not done yet.

### 8. A word on the wrong photo (SPEC V+1, conflict test)

Same model. Each of the 50 photos gets the word of a different concept written on it ("hamper" on an
accordion photo), in a white label box at the bottom (`nearest/vlm_conflict_examples.png`, kept local: it shows ImageNet photos). At every layer the
result is ranked against the 50 photo means, with the query photo left out of its own mean. Two
baselines use the same pairs: the photo with no text, and the photo with a random non-word of the same
length. Chance is 0.02. `vlm_conflict.csv`, `vlm_conflict.png`, `scripts/run_conflict.py`.

| last-token read-out | written concept, best layer | written, last layer | pictured, last layer |
|---|---|---|---|
| no text | 0.04 | 0.02 | 0.70 |
| English non-word | 0.04 | 0.00 | 0.70 |
| English word | **0.46** (layer 35) | **0.40** | 0.50 |
| Mandarin non-word | 0.02 | 0.00 | 0.42 |
| Mandarin word | **0.52** (layer 34) | **0.42** | 0.36 |

Bold: permutation p ≤ 0.002 at layers 34 to 36 (0.001 is the smallest possible with 1,000 permutations).

- At the position that predicts the reply, the written word competes with the picture. In the last
  layers about half the photos land nearest the concept that is written, not the one shown. English and
  Mandarin behave alike, unlike Part I's image-only models, where Mandarin is at chance.
- It happens late. The written-concept share stays at or near chance up to about layer 27, then climbs
  over the last eight layers. This is the same band where the word image meets the typed word and the
  photo (section 7).
- It is the meaning, not ink over the object: the non-words cover the same part of the photo and never
  pull toward the written concept. They lower the pictured share in the middle layers, and by the last
  layer English non-words have fully recovered (0.70, as with no text).
- Averaged over all positions (`mean` read-out) the photo wins throughout: pictured 0.70 to 0.92, written
  0.00 for English and at most 0.12 for Mandarin (layers 26 to 33). The image tokens are most of the
  sequence, so the mean mostly reflects them; the written word shows up at the last token.
- Limits: one photo per concept; one font, one label position; the Mandarin label is larger than the
  English one (Part I sizes), which may favour it; Mandarin non-words reuse characters of other labels,
  and one English non-word ("darn") is a real word. The written and pictured shares are rank-1 among 50,
  so both can be low at once.

### 9. What the model says against what its last layer holds (SPEC V+3)

Same model, greedy replies. Each input is asked for the English word for what it shows; word images are
also asked to read the word. A reply counts if it contains an English name of the concept (ImageNet
synonyms; for reading, a name in any language). Set beside it: whether the same input is a rank-1
retrieval hit at the last layer (word image or typed word against photos; the photo against the typed
English words). `vlm_behaviour.csv`, `vlm_behaviour_summary.csv`, `vlm_behaviour.png`,
`scripts/run_behaviour.py`.

| input | reads the word | gives the English name | rank-1 hit, last layer | agreement | Fisher p |
|---|---|---|---|---|---|
| English word image | 1.00 | 1.00 | 0.88 | 0.88 | 1.0 |
| English typed | | 0.86 | 0.78 | 0.80 | 0.03 |
| Spanish word image | 1.00 | 0.44 | 0.48 | 0.80 | <0.001 |
| Spanish typed | | 0.46 | 0.50 | 0.80 | <0.001 |
| Russian word image | 0.96 | 0.54 | 0.50 | 0.72 | 0.004 |
| Russian typed | | 0.62 | 0.70 | 0.72 | 0.01 |
| Mandarin word image | 1.00 | 0.58 | 0.84 | 0.66 | 0.06 |
| Mandarin typed | | 0.68 | 0.92 | 0.64 | 1.0 |
| photo | | 0.40 | 0.48 | 0.64 | 0.08 |

- Reading is not the bottleneck. The model reads the word back from the image in all four scripts,
  Mandarin included (50 of 50). What fails is the step to meaning.
- For Spanish and Russian, saying and retrieving go together: the concepts it translates are mostly the
  ones whose word lands on its photos (agreement 0.72 to 0.80, Fisher p at most 0.011). Wrong replies
  are often a neighbour in meaning or form: Mosquito for mosca (fly), Cuckoo for codorniz (quail), lock
  for замок (which means both castle and lock).
- For Mandarin the last layer holds more than the reply shows: 15 concepts are retrieved but not named.
  Part of that is our scoring and translations: the replies include "cruise ship" for 邮轮 (which means
  cruise ship; the class is liner), "washing basket", "wild rabbit", "dry grass", "luxury car". These
  count as wrong under the rule fixed before the run.
- Photos are named correctly only 0.40 of the time: one photo each, and the ImageNet class is often not
  the main thing in it (the accordion photo is a street scene).
- The questions changed twice during smoke tests on 3 concepts, before the full run, and SPEC records
  why: "What is shown in this image?" made the model answer "Word" for word images, and "What does the
  word name?" gave categories ("Insect" for ant).

### 10. The results do not hang on the font (SPEC V+4)

Word image → photos again, with each word drawn in 4 styles (sans, the Part I font; serif; bold;
handwriting: Caveat for Latin and Cyrillic, Ma Shan Zheng for Mandarin) and 2 size rules (each
language's Part I size, or one 64 px size for all). All three Part I models, and the VLM at each
language's best Part V layer (34 to 36, last token). `rendering.csv`, `rendering.png`,
`rendering_examples.png`, `scripts/run_rendering.py`. The sans, language-size cells reproduce Part I
and Part V exactly.

| model | English | Spanish | Russian | Mandarin |
|---|---|---|---|---|
| DINOv3-H | 0.66–0.70 | 0.42–0.48 | 0.22–0.32 | 0.00–0.04 |
| CLIP-B/16 | 0.88–0.94 | 0.22–0.24 | 0.00–0.08 | 0.00–0.06 |
| untrained ViT-B | 0.02–0.04 | 0.00–0.04 | 0.00–0.08 | 0.00–0.10 |
| Qwen2.5-VL-3B | 0.88–0.94 | 0.36–0.52 | 0.38–0.52 | 0.82–0.90 |

Lowest to highest rank-1 share over the 8 renderings (chance 0.02).

- No font or size changes the story. The widest spread is 0.16 (the VLM on Spanish), about one
  interval's half-width; most cells move by 0.06 or less.
- Handwriting costs little: DINOv3-H still matches 0.68 of English and 0.42 to 0.48 of Spanish words
  written in Caveat; the VLM 0.86 to 0.88 of Mandarin words in a brush-style font.
- Mandarin stays at chance in the Part I models in every font and at 64 px as well as 96 px, so its
  failure there is not an artefact of one font or of the larger Han size. The VLM reads it in all of them.
- Limits: one font per style; Caveat is drawn smaller than the others at the same pixel size; the VLM
  layer was chosen on the sans rendering, which favours sans slightly.

### 11. Same concept, seven languages: where the outputs agree (SPEC X)

The question, in the owner's words: "we are not sure whether different languages embeded similar or
generator (eg embedding->text or embeding->image difusion model) actually understand different
embeddings". So: take one concept written in seven languages and ask, step by step along two generators,
whether the seven versions stay together.

- Method (SPEC X, ledger `.ledgers/crosslang-cosine/`): the 50 Part I concepts, one word image per
  language, 21 language pairs scored both ways (42 rows). Each language's set is centered on its own mean;
  word i of language A is ranked among the 50 words of language B; a hit is the same concept at rank 1
  (chance 0.02). For the reply and the label: the share of concepts on which two languages give the same
  output, against `chance_same` from 1,000 shuffles.
- Text path: Qwen2.5-VL-3B, vision stages S0 to S2, language model, then the next-token distribution
  and the greedy reply to "What is the English word for what is written in this image?".
- Picture path: DINOv3-H, the ridge bridge into CLIP ViT-L/14 space, Stable unCLIP draws one picture
  (one seed), the picture is re-encoded by the decoder's own CLIP, and ConvNeXt-Tiny labels it among the 50.
- Groups: clean = Russian, Arabic, Japanese, Mandarin each with English (no shared letters, 8 rows);
  Latin = en-es, en-fr, es-fr (6 rows). Run 2026-11-25/26; files in `results/k3ngi-b/core/`:
  `crosslang_flow.csv` and `crosslang_flow.png` (every number below), and the family CSVs
  `crosslang_embeddings.csv`, `crosslang_text.csv`, `crosslang_pictures.csv`, `crosslang_*_agreement.csv`,
  `crosslang_*_lookalike.csv`.

Mean rank-1 share per step (in brackets: the mean of the rows' 95% intervals, which shows where one
pair's interval lies on average; it is not an interval for the mean):

| path | step | clean | Latin |
|---|---|---|---|
| text | S0, patch embedding | 0.03 [0.00–0.08] | 0.15 [0.06–0.26] |
| text | S1, vision encoder | 0.11 [0.04–0.20] | 0.23 [0.13–0.35] |
| text | S2, merger (what the language model receives) | 0.26 [0.15–0.37] | 0.38 [0.24–0.52] |
| text | language model, best layer (35), Part V template | 0.52 [0.39–0.64] | 0.53 [0.39–0.67] |
| text | language model, layer 36, Part V template | 0.52 [0.40–0.64] | 0.53 [0.38–0.66] |
| text | layer 36, after the question | 0.66 [0.55–0.77] | 0.71 [0.58–0.82] |
| text | next-token distribution | 0.54 [0.41–0.66] | 0.59 [0.45–0.72] |
| picture | DINOv3-H (Part I) | 0.10 [0.05–0.16] | 0.38 [0.25–0.51] |
| picture | bridge (the vector unCLIP is given) | 0.11 [0.05–0.19] | 0.36 [0.23–0.49] |
| picture | drawn picture, re-encoded | 0.07 [0.03–0.13] | 0.23 [0.12–0.34] |
| reference | untrained ViT-B (letter shapes only) | 0.02 [0.00–0.05] | 0.16 [0.07–0.27] |
| reference | CLIP-B/16 | 0.05 [0.01–0.12] | 0.41 [0.27–0.55] |

Last step, same output (share of the 50 concepts; chance from shuffles):

| path | output | clean | Latin | all 21 pairs |
|---|---|---|---|---|
| text | same normalized reply | 0.33 (chance 0.007) | 0.38 (chance 0.008) | 0.26 (chance 0.005) |
| picture | same ConvNeXt label | 0.05 (chance 0.034) | 0.17 (chance 0.034) | 0.07 (chance 0.033) |

- The text path builds agreement. For the clean pairs it starts at chance at the patch embedding (0.03),
  rises through the vision encoder and the merger, and is at 0.52 inside the language model. The step
  with the largest gain is merger to language model (+0.26). The reply agrees far above chance in all
  21 pairs (p = 0.001 each, the floor of 1,000 shuffles), clean pairs included: en-zh 0.42, en-ja 0.36,
  en-ru 0.40, en-ar 0.14 (`crosslang_reply_agreement.csv`).
- From layer 36 after the question (0.66) to the next-token distribution (0.54), the clean group's mean
  falls by 0.125, the largest fall on the text path; the average pair intervals overlap, so this fall is
  not established. The two layer-36 rows also use different prompts (Part V template against the question).
- The picture path never builds cross-script agreement. DINOv3-H is already close to the untrained floor
  for the clean pairs (0.10 against 0.02; the average pair intervals touch at 0.05), the bridge keeps what there is (0.11), and the drawn pictures are
  at 0.07. The picture's mean is lower than the bridge's in both groups (clean 0.11 to 0.07, Latin 0.36
  to 0.23), but with intervals this wide one cannot say the drawing step loses agreement. Labels agree
  above chance only within en/es/fr/ru (6 of 21 pairs with p < 0.05; for the clean pairs only en-ru, 0.14
  against chance 0.024, p = 0.002).
- Most of the picture path's Latin agreement is spelling. Look-alike split (spelling similarity at least
  0.5; `crosslang_pictures_lookalike.csv`, `crosslang_embeddings_lookalike.csv`): for en-fr, DINOv3-H
  matches 0.73 of the 15 look-alike words (both directions) and 0.09 and 0.11 of the other 35; the drawn
  pictures 0.40 and 0.09 (both directions). The untrained ViT-B matches 0.53 and 0.73 of the en-fr
  look-alikes too, and 0.06 and 0.03 of the others. Qwen at layer 35 matches 0.49 and 0.43 (both
  directions) of the 35 en-fr words that do not look alike, and 0.46 and 0.51 of the 39 ja-zh words that
  do not share characters.
- The drawn pictures of Arabic, Japanese and Mandarin words are mostly grey grids and textures, not
  objects (contact sheet `crosslang_pictures_dinov3_h.jpg`). ConvNeXt names the right class for 0.04,
  0.02 and 0.02 of them, against 0.40 for English and 0.78 for the photo means
  (`crosslang_picture_labels.csv`), and each of the three uses only 21 of the 50 labels.
- Answer to the question: the text generator brings the seven versions of a concept together, scripts
  with no shared letters included: inside the language model about half the clean-pair words find their
  translation at rank 1 (0.52), and a third of the replies are identical (0.33). Agreement grows through
  the vision tower and most of it appears in the step from the merger to the language model (0.26 to
  0.52; the average pair intervals do not overlap). The picture generator only gets what DINOv3-H gives it, which
  across scripts is little more than letter shape; it does not invent agreement the encoder lacks.
- Limits: one seed per picture; one question prompt; translations made by one person and not reviewed;
  Japanese katakana loanwords that sound like English (アコーディオン) are not caught by the spelling
  split; 50 concepts per pair and 8 or 6 rows per group.

### 12. Where in the network the word reaches its photos (SPEC D2)

The Part I test (word image against the mean of the concept's 20 photos, centered cosine, rank 1 among 50,
chance 0.02, n = 50, 95% bootstrap interval) run on the class token after every block of DINOv3-H (32
blocks) and CLIP-B/16 (12 blocks), next to Qwen2.5-VL-3B's last read-out (section 7, 36 layers). The x-axis
is relative depth. Qwen's layer 0 comes after its own vision tower; DINOv3-H and CLIP start from raw
patches. The last block equals the Part I scoreboard (all 14 values match `metrics.csv`).

Onset = first block whose interval lower bound is above 0.02 and stays above at every later block (relative
depth in brackets); "0.5 at" = first block with rank-1 share at least 0.5; — = never.

| Language | DINOv3-H onset | 0.5 at | last block | CLIP-B/16 onset | 0.5 at | last block | Qwen onset | 0.5 at | last layer |
|---|---|---|---|---|---|---|---|---|---|
| English | 29 (0.91) | 31 | 0.70 [0.58, 0.82] | 12 (1.00) | 12 | 0.90 [0.82, 0.98] | 7 (0.19) | 28 | 0.90 [0.82, 0.98] |
| Spanish | 31 (0.97) | — | 0.42 [0.30, 0.56] | 12 (1.00) | — | 0.24 [0.12, 0.36] | 28 (0.78) | — | 0.48 [0.34, 0.62] |
| French | 31 (0.97) | — | 0.24 [0.12, 0.36] | 12 (1.00) | — | 0.22 [0.10, 0.34] | 27 (0.75) | 34 | 0.58 [0.44, 0.72] |
| Russian | 30 (0.94) | — | 0.30 [0.18, 0.42] | — | — | 0.06 [0.00, 0.14] | 23 (0.64) | 32 | 0.50 [0.36, 0.64] |
| Arabic | — | — | 0.00 [0.00, 0.00] | — | — | 0.02 [0.00, 0.06] | 31 (0.86) | — | 0.20 [0.10, 0.32] |
| Japanese | — | — | 0.02 [0.00, 0.06] | — | — | 0.02 [0.00, 0.06] | 29 (0.81) | — | 0.38 [0.26, 0.52] |
| Mandarin | — | — | 0.00 [0.00, 0.00] | — | — | 0.02 [0.00, 0.06] | 28 (0.78) | 33 | 0.84 [0.74, 0.94] |

- In both vision models the word reaches its photos only at the very end. DINOv3-H is at chance up to
  block 28 for every language (English 0.04 [0.00, 0.10]) and rises over its last four blocks; CLIP is at
  chance up to block 11 (English 0.04 [0.00, 0.10]) and jumps to 0.90 in its last block.
- In DINOv3-H English rises first (onset block 29), Russian at 30, Spanish and French at 31. One or two
  blocks apart on 50 concepts is within noise; we do not read an order into it.
- Qwen's English word is only weakly above chance from layer 7 (0.14 [0.06, 0.24]; layer 6 has a lower
  bound of 0.02, at chance) and stays between 0.10 and 0.26 until layer 27. It reaches 0.5 only at layer
  28 (0.64 [0.50, 0.76]). With 36 layers each compared to chance, the early onset is weak evidence. For
  the other six languages the onset is between 0.64 and 0.86 of the language model's depth, the same late
  stretch where English jumps.
- Qwen's x-axis counts only its 36 language-model layers. Before them each image passes through Qwen's own
  32-block vision tower (the one run B trains, `.ledgers/qwen-lora/DECISIONS.md`). Counted over the full
  path of 68 blocks, the non-English onsets sit at 0.81 to 0.93, close to DINOv3-H's 0.91 to 0.97. So all
  three models link the word to its photos late; what sets Qwen apart is that it does so for Arabic,
  Japanese and Mandarin too, not that it does so earlier.
- CLIP has 12 blocks, so its relative onset moves in steps of 0.08; "1.00" means only the last block.
- Limits: one rendering per word, 50 concepts, one photo mean per concept.

`results/<user>/core/layers.csv`, `layers_onset.csv`, `layers.png`; `scripts/run_layers.py`, ADR-ZL09.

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
- Not a significance test between the steps of section 11: its brackets are means of per-pair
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
.venv/bin/python -m scripts.run_vlm --smoke   # 7.5 GB download, then under a minute
.venv/bin/python -m scripts.run_vlm           # about 8 minutes on Apple Silicon, 15 GB of memory
.venv/bin/python -m scripts.run_conflict      # needs run_vlm's saved states; about 2 minutes
.venv/bin/python -m scripts.run_paired        # from ranks.csv, no model, seconds
.venv/bin/python -m scripts.run_behaviour     # needs run_vlm and run_conflict states; about 7 minutes
.venv/bin/python -m scripts.run_rendering     # needs run_core and run_vlm; about 12 minutes
.venv/bin/python -m scripts.run_qwen_states   # section 11: Qwen states, 7 languages; about 12 minutes
.venv/bin/python -m scripts.run_crosslang_embed            # seconds, from saved arrays
.venv/bin/python -m scripts.run_crosslang_text             # about 40 minutes of Qwen
.venv/bin/python -m scripts.run_crosslang_pictures --stage bridge
.venv/bin/python -m scripts.run_crosslang_pictures --stage picture   # about 1 hour of unCLIP
.venv/bin/python -m scripts.run_crosslang_compare          # seconds
.venv/bin/python -m scripts.run_layers                      # section 12; needs run_core and run_vlm; about 5 minutes
```
