# Findings so far

Date: 2026-11-20. Branch: `feature/core-word-photo`. Method details: `SPEC.md`.

## Question

A vision model turns an image into a vector. Gjølbye et al. (2026, arXiv:2610.13252) claim that some
vision models trained on images only, with no text, have still learned what written words mean: the
image of the letters "tiger" ends up close to photos of tigers.

We test three views of the same concept:

1. an image of the English word, black on white ("tiger")
2. an image of the Mandarin word, black on white ("老虎")
3. the average of 20 real photos of the thing

and ask, for each pair of views, whether the model puts the matching ones closest together.

## Setup

- 50 names drawn at random (seed 0) from the paper's 200 curated ImageNet class names.
- 20 ImageNet validation photos per name.
- Mandarin words translated by hand (`data/translations_zh.tsv`), one to five characters.
- For each query (say the word image "tiger"), the 50 candidates (say the 50 photo averages) are ranked by
  cosine similarity, after subtracting each set's own mean. A hit is the correct concept at rank 1.
  Guessing gives 1 in 50, which is 2%.
- Models: DINOv3-H (images only, the paper's claim), CLIP-B/16 (trained with captions, the reference),
  an untrained ViT-B (the floor).
- Runtime: about 3 minutes on Apple Silicon.

## Results

Share of the 50 concepts matched at rank 1 (chance 0.02). In brackets: median rank of the correct
concept (1 is best, 25 is what guessing gives).

| model | English word to photos | Mandarin word to photos | Mandarin word to English word |
|---|---|---|---|
| DINOv3-H | **0.70** (1) | 0.00 (28) | 0.00 (18.5) |
| CLIP-B/16 | **0.90** (1) | 0.02 (30) | 0.02 (21.5) |
| untrained ViT-B | 0.04 (26) | 0.02 (26.5) | 0.00 (29.5) |

Permutation p-values: English word to photos p = 0.0001 for DINOv3-H and CLIP. Everything else is
p > 0.25, except CLIP Mandarin to English at p = 0.046, which is one borderline value among nine tests
and not a finding. Full numbers: `results/<user>/core/metrics.csv`.

### 1. English words land on their photos

DINOv3-H, which never saw text labels, matches 35 of 50 written English words to the right photos.
CLIP matches 45 of 50. The untrained model matches 2 of 50, which is chance. This reproduces the
direction of the paper's Table 2 (DINOv3-H 0.645 and CLIP 0.855 top-10 among 1,000 classes; untrained
0.005).

The result does not depend on which 50 names are drawn. Three random samples
(`results/<user>/core/seed_check.csv`):

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| DINOv3-H | 0.70 | 0.72 | 0.72 |
| CLIP-B/16 | 0.90 | 0.88 | 0.90 |
| untrained ViT-B | 0.04 | 0.02 | 0.00 |

### 2. Mandarin words do not

For Mandarin, both trained models are at chance, against photos and against the English word. In these
models the image of "灯塔" is no closer to lighthouse photos, or to the image of "lighthouse", than to
anything else. The link between written word and object exists for English and is absent for Mandarin.

### 3. Words DINOv3-H misses

DINOv3-H fails on some English words that CLIP gets: limo (rank 37), robin (34), liner (34), hay (30),
acorn (25), hare (23). Per-word ranks: `results/<user>/core/ranks.csv`. We have not yet tested what
these words have in common.

## What this means

- An image-only model has linked the shapes of English words to the look of the objects they name.
  Nobody trained it to read. The paper's suggested cause, which neither they nor we have tested, is
  text that appears inside training photos (signs, packaging, captions burned into images).
- The Mandarin result is consistent with that explanation: if the link comes from text seen in
  training photos, it should exist only for scripts and words that were common there. It is equally
  consistent with other explanations, so it is support, not proof.
- CLIP failing on Mandarin too is worth noting: the reference model was trained on mostly English
  captions, so "trained with language" does not mean "reads every script".

## What this does not show

- Not language understanding. The test links one word's shape to one object's appearance.
- Not the paper's numbers. We rank among 50 candidates, the paper among 1,000; we use one plain
  rendering per word, the paper averages 96 photo backgrounds with a control image subtracted.
- Not that these models cannot represent Chinese characters at all. We only tested whether Mandarin
  words link to photos and to English words, with one font and one rendering.
- The Mandarin translations were made by one person and not reviewed. Some names have no short
  everyday Mandarin word (burrito, bagel, limo), so the Mandarin words are on average rarer and longer
  than the English ones.

## Next

- Have a Chinese reader review `data/translations_zh.tsv`.
- Test whether the English misses are the rarer words (the paper's list has word frequencies).
- Check whether Mandarin word images are distinguishable from each other at all in these models, to
  separate "cannot tell the characters apart" from "tells them apart but has no meaning for them".
- Try a model trained on Chinese data (for example a Chinese CLIP) as the reference for Mandarin.

## Reproduce

```bash
bash scripts/setup.sh
.venv/bin/python -m scripts.run_core
.venv/bin/python -m scripts.seed_check
```
