# SPEC: do a written word, in several languages, and photos of the thing land together?

Bare-bones test built on Gjølbye et al. (2026, arXiv:2610.13252). The earlier, larger reproduction
(photo backgrounds, phase-randomized controls, synonym/antonym retrieval, radical control) is frozen in
`legacy/`; this is the base to build on.

## Question

For a frozen vision model, several views of one concept: an image of the word in each of seven languages
and the average of photos of the thing. Which views does the model put close together? English word
against photos is the paper's word-class alignment (its Section 5, Table 2), cut down to run in under
5 minutes. The other languages are our extension.

## Data

- `data/paper_class_names.tsv`: the paper's 200 curated single-word ImageNet-1k class names, with WordNet
  id, ImageNet class index and category. Source: `lexicon/class_names.tsv` (rows with decision = keep) in
  github.com/gjoelbye/vision-word-semantics, MIT license.
- Concepts: `N_CONCEPTS = 50` names drawn uniformly at random from the 200, `SAMPLE_SEED = 0`
  (`src/concepts.py`). Change either in `src/config.py`, then rerun `scripts/fetch_photos.py`.
- Photos: the first 20 ImageNet validation photos of each concept's class, from the ungated copy
  `benjamin-paine/imagenet-1k-256x256`, center-cropped to 224x224. `data/photos/manifest.json` lists the
  sample and the exact photos and is committed; the images are not.
- Translations: `data/translations.tsv`, one column per language (es, fr, ru, ar, ja, zh), made by hand.
  Covers the default sample only; a new sample needs new rows. Languages, scripts, fonts and starting
  font sizes are in `src/config.py` (`LANG_NAMES`, `SCRIPTS`, `FONTS`, `FONT_SIZE`).
- Word images: black text centered on white, 224x224, Noto Sans family (Arabic, JP and SC variants where
  needed). Latin and Cyrillic start at 52 px, Arabic 64 px, Japanese and Mandarin 96 px; the size shrinks
  until the text is at most 200 px wide. One image per word. Arabic is shaped right to left by Pillow's
  raqm layout.

## Models

`dinov3_h` (the paper's claim: meaning from images alone), `clip_b16` (language-supervised reference),
`untrained_vitb` (random-init floor). Embedding: class token of the final block, before the final norm.

## Computation

N = number of concepts.

- N vectors per view: one per language (one embedding per word image) and `photo` (mean embedding of
  the concept's 20 photos).
- Pairs, written query_candidate: `<lang>_photo` for all seven languages and `<lang>_en` for the six
  non-English ones. For a pair with query set `Q` and candidate set `C`:
- `centered` (headline): subtract the mean of `Q` from `Q` and the mean of `C` from `C`, then
  `S[i, j] = cos(Q[i], C[j])`. `raw`: the same without centering.
- `top1`, `top5`: share of queries whose own concept is among the 1 or 5 most similar candidates.
  Chance 1/N and 5/N. `median_rank`: median rank of the own concept (1 = best).
- `match_cos`: mean of the diagonal of `S`. `gap`: that minus the mean of the rest. `p_perm`: one-sided,
  10,000 shuffles of which word goes with which concept.

## Outputs (`results/<user>/core/`)

`metrics.csv` (one row per model x pair x variant), `ranks.csv` (rank of the own concept per word, model
and pair), `heatmap_<model>.png` (centered `S` for the three pairs), `words.png` (the rendered word images),
`spelling.csv` (each translation and its spelling similarity to the English name, `src/spelling.py`),
`spelling_split.csv` (Spanish and French rank-1 share for words that do and do not look like English),
`nearest_photos.csv` (`scripts/nearest_photos.py`: nearest single photos per word),
`site_data.json` (centered `S` matrices for the results website), `seed_check.csv` (`scripts/seed_check.py`:
`en_photo` on other random samples).

## Differences from the paper's Table 2

| | paper | here |
|---|---|---|
| names | all 200 | random 50 of the 200 |
| word vector | word image minus phase-randomized control, averaged over 96 photo backgrounds and 24 typographic settings | one black-on-white image, no control |
| photo vector | mean over the class's validation photos | mean over 20 of them |
| photo centering | mean of all 1,000 class means | mean of the 50 sampled class means |
| candidates when ranking | 1,000 classes | the 50 sampled classes |

So `top1`, `top5` and `median_rank` are far easier here and not comparable with the paper's numbers.
`match_cos` is the closest counterpart of the paper's matched cosine, but the centering differs.

## Parked

- Centering over all 1,000 classes and ranking among them (needs all 50,000 validation photos embedded).

## Limits

- 50 names is one random draw; scores will move with the seed. top1 moves in steps of 0.02.
- One font, one rendering per word, plain white background.
- Translations are unreviewed and not matched for frequency or length; long words render smaller.
- `<lang>_en` pairs are confounded by spelling: words spelled alike are similar pictures. Use
  `<lang>_photo` for claims about meaning.
- Photos are not screened for visible text (the paper found this makes little difference: 0.230 vs 0.234).
