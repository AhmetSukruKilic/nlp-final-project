# SPEC: do a written word, in several languages, and photos of the thing land together?

Bare-bones test built on Gjølbye et al. (2026, arXiv:2610.13252). The earlier, larger reproduction
(photo backgrounds, phase-randomized controls, synonym/antonym retrieval, radical control) is frozen in
`legacy/`; this is the base to build on.

This file has two parts. Part I, below, is built and has results. Part II, at the end, is the plan for
the expansion.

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

---

# Part II: planned expansion (partly built)

Everything above is built and has results (`FINDINGS.md`). This part is the plan for what comes next.

Status (2026-11-21): V minimal version built (`FINDINGS.md` section 7); V in full, V+ (extensions to
V), E0, A to D and the polysemy mini-test not built yet. Part F (LoRA fine-tune of the
VLM, added 2026-11-25) is planned for the report, not built yet.

## Schedule and priorities (updated 2026-11-20)

From the course slides (lectures 8.1 and 9.1):

- **Presentation: Friday 27 November 2026**, strictly 8 minutes, slides or PDF submitted beforehand.
- **Report: last day of revision week** (date not given in the slides; check the course page).
- The course LLM API may be used for the project.

One week is not enough for all of Part II. Proposed order (recommended on 2026-11-20, to be confirmed by
the team):

| priority | part | for |
|---|---|---|
| 1 | **V. One VLM: word as text, word as pixels, thing as photo** (minimal version) | presentation |
| 2 | Slides: Part I results, then V | presentation |
| 3 | V in full (agreement scores, more words), V+5, V+1, D1, polysemy mini-test | report |
| 4 | E0 + B (translation), C (zero-shot classification) | report, if time allows |
| 5 | A (WordSim-353, analogies), D2 | last; A is the riskiest for the least payoff |
| 6 | F. Fine-tuning the VLM (LoRA) | report |

V comes first because it is the instructor's own suggestion (see `legacy/CONTEXT.md`, follow-up
feedback: use one VLM, give it a blank image when only text is processed), it continues the Part I
story, and it is the most language-model-centred part.

### Course overlap

The NLP course rules say the group project must be "a new project, cannot use previous/other course
projects". The topic would also fit ELEC4542 (any topic in deep learning and computer vision; code, a
4-page report and a 5-minute video). Do not submit the same work to both without written permission from
both instructors. If both are wanted, the proposed split is: ELEC4542 takes the vision half (Part I:
image-only models reading rendered words, nearest photos, diffusion decoder), NLP takes the language
half (Part V and the rest of Part II), with the shared code base disclosed to both.

## Thesis

The core test shows that DINOv3-H, trained on images only, links written words to the things they name,
in several languages. Part II treats the model as an accidental **word-embedding model** and asks, with
the course's own tools: how good are its word vectors, what can be done with them, why do they exist,
and (Part V) what changes in a model that was trained on both pixels and text.

| part | question | course material |
|---|---|---|
| E0 | shared vocabulary and embedding cache | Lecture 1.2 preprocessing |
| A | how do vision word vectors compare with text word vectors? | Lecture 3 word embedding, intrinsic evaluation |
| B | can the model translate words it was never taught? | Lecture 6 and 6.2, MT and alignment |
| C | can it classify photos from a written label, in any language? | Lecture 1.2 ranked retrieval, Lecture 2 classification and its metrics |
| D | which words does it read, and where in the network? | Lecture 2.2 logistic regression, Lecture 1.X tf-idf, Lecture 7 Transformer |
| V | inside one vision-language model, where do the pixels of a word become the word? | Lecture 10.3 grounding and multimodal LLMs, Lecture 8.1 layers and contextual vectors, Lecture 9.2 adapters |

The framing for the whole project is the symbol grounding problem of Lecture 10.3: tying a word to
something in the world.

Languages for A to D: English, Spanish, French, Russian (the ones with signal in Part I). Arabic,
Japanese and Mandarin stay in the Part I scoreboard as negative results.
Models throughout: `dinov3_h`, `clip_b16`, `untrained_vitb`.

## E0. Shared foundation

Replaces the hand translations with public dictionaries and caches one embedding per word.

- **Dictionaries:** MUSE bilingual dictionaries (checked 2026-11-20, public):
  `https://dl.fbaipublicfiles.com/arrival/dictionaries/<l>-en.0-5000.txt` (train split) and
  `<l>-en.5000-6500.txt` (test split) for `l` in es, fr, ru. One "source target" pair per line; a source
  word can have several valid targets.
- **Filter:** both words alphabetic, one token, 3 to 12 letters, lowercase. Per language keep the first
  2,000 distinct source words of the train split and the first 1,000 of the test split. English
  vocabulary = every English target of a kept source word.
- **Word properties** (`data/vocab/<l>.tsv`): `word`, `split`, `zipf` (`wordfreq.zipf_frequency`,
  package checked on PyPI), `length`, `spelling_similarity` to its closest English target
  (`src/spelling.py`).
- **Embedding cache:** `results/<user>/embeddings/vocab_<model>_<lang>.npz` with `words` and `emb`, one
  black-on-white image per word, same rendering as Part I. About 15,000 images; DINOv3-H runs about
  7 images per second, so about 40 minutes once.
- **Centering:** every vector is centered over its own language's vocabulary before any cosine.
- **Text baseline:** fastText aligned vectors `wiki.<l>.align.vec`
  (`https://dl.fbaipublicfiles.com/fasttext/vectors-aligned/`, checked). The files are 2 to 6 GB and sorted
  by frequency; read only the first 200,000 lines of each.
- **Form baseline:** character 2-gram and 3-gram tf-idf vectors of the spelled word (Lecture 1.X),
  cosine similarity. This is what a model that only sees letter shapes could know.

Done when: the three vocabularies and all caches exist and a test checks that every kept word renders
with the configured font.

## A. Vision word vectors against text word vectors

- **A1 Word similarity (English):** WordSim-353. Spearman correlation between human scores and cosine of
  centered vision vectors, over pairs where both words are single tokens. Report the number of pairs
  used.
- **A2 Analogies (English):** Google analogy set, capital-country and plural sections, 3CosAdd with the
  three query words excluded, top-1 accuracy. The paper reports consistent capital offsets; this tests
  whether they support retrieval.
- **A3 Space comparison (all four languages):** sample 1,000 words per language. Spearman correlation
  between the vision model's pairwise cosines and fastText's, over all word pairs. Then the partial
  correlation controlling for form (character n-gram cosine) and length difference. Significance by
  permuting word labels (Mantel test), 1,000 permutations. This is the partial-correlation analysis of
  the original proposal, now on any language.
- **Reference rows:** fastText itself (ceiling for A1, A2), untrained ViT-B (floor), character n-gram
  vectors (form only).
- **Output:** `results/<user>/core/intrinsic.csv`: `model, lang, test, n, score, p`.

Done when: all three tests have a row for every model and reference, with the same word lists.

## B. Translation without text

Bilingual lexicon induction (the task of building a dictionary from two embedding spaces) for
es→en, fr→en, ru→en. Candidates are all words of the English vocabulary. A translation counts as right
if it is any of the dictionary's targets for that source word.

- **B1 No training:** nearest English word image by centered cosine.
- **B2 Learned map:** fit an orthogonal map (Procrustes) and a ridge map from the source language's
  vectors to English vectors on train-split pairs; evaluate on test-split words only. Learning curve
  over 250, 500, 1,000 and 2,000 training pairs.
- **B3 Photo pivot (small, optional):** for the paper's 200 class names only: source word → nearest
  class photo mean → that class's English name.
- **Metrics:** precision at 1 and at 5, mean reciprocal rank.
- **Baselines:** aligned fastText nearest neighbour (ceiling), character n-gram nearest neighbour (pick
  the most similarly spelled English word: the form-only translator), untrained ViT-B.
- **Controls:** every score also split by spelling similarity to the correct target (below 0.5 or not)
  and by frequency tercile. A claim of translation rests on the "below 0.5" rows only, and for Russian
  on all rows (different alphabet).
- **Output:** `results/<user>/core/translation.csv`: `model, pair, method, n_train, split_group, n,
  p_at_1, p_at_5, mrr`, plus `translation_examples.csv` (source, top 5 predicted, correct).

Done when: B1 and B2 are reported for three language pairs and three models with all baselines, and the
form-only translator is beaten or the report says it is not.

## C. Classifying photos from a written label

- **Photos:** the paper's 200 classes, 20 validation photos each (4,000 photos, about 10 minutes of
  DINOv3-H). Photo vectors are centered with the mean of a separate set of photos (the 4,750 bridge
  photos of `scripts/generate.py`), so no test photo is used for centering.
- **Labels:** the 200 class names rendered as images, in English, and in Spanish, French and Russian
  where the MUSE en-`l` dictionary has the name (report coverage; no hand translation).
- **Photo → label (classification):** each photo is assigned the nearest label image. Top-1 and top-5
  accuracy, mean reciprocal rank, macro precision, recall and F1 over classes.
- **Label → photo (retrieval):** for each label, rank all 4,000 photos. Mean average precision and
  precision at 10.
- **Baselines:** CLIP-B/16 used the normal way (its text encoder, prompt "a photo of a {name}"); CLIP with
  rendered labels; untrained ViT-B; chance 1/200.
- **Output:** `results/<user>/core/zeroshot.csv`: `model, label_lang, label_kind, direction, n, top1,
  top5, mrr, macro_p, macro_r, macro_f1, map, p_at_10`.

Done when: the table exists for four label languages and the per-class F1 list is saved for error
analysis.

## D. Why it works

- **D1 Which words (logistic regression, Lecture 2.2):** one row per (model, language, word). Outcome:
  the word's correct English translation is ranked first in B1. Features, standardized: `zipf`, `length`,
  `spelling_similarity`, character n-gram cosine to the target, rendered font size. Fit one model per
  (vision model, language) with L2 regularization. Report coefficients with bootstrap 95% intervals
  (1,000 resamples) and 5-fold cross-validated AUC. The paper guesses that reading comes from text seen
  in training photos; if so, frequency should predict success after spelling is accounted for.
- **D2 Where in the network (Lecture 7):** save the class token after every transformer block for the
  Part I set (50 concepts, 7 languages, 1,000 photos). For each block: rank-1 share of word against
  photos, per language, plus the spelling-only score (word against the English word) to see where form
  and meaning separate. Photos are embedded once per block; about 4 minutes extra per model.
- **Output:** `why_regression.csv` (`model, lang, feature, coef, ci_low, ci_high, auc`), `layers.csv`
  (`model, block, pair, top1`), `layers_<model>.png`.

Done when: both tables exist and the layer plot is on the results page.

## V. One VLM: word as text, word as pixels, thing as photo

Part I found that an image-only model links English word images to photos and fails on Mandarin. A
vision-language model (VLM) is trained on pixels and text together. Inside one such model, at which
layer does the image of a word start to behave like the word, and like the thing?

- **Model:** one small open VLM, `Qwen/Qwen2.5-VL-3B-Instruct` (about 7.5 GB download). Tested on this
  machine on 2026-11-21: loads on Apple Silicon in float32 (about 15 GB in memory), accepts an image and
  returns the hidden state of every layer (37 states).
- **Three routes for each concept**, all through the same fixed prompt template, same number of image
  tokens, same read-out position:
  1. `pixels`: an image of the word (Part I rendering), neutral filler in the text slot.
  2. `text`: a blank white image, the word typed in the text slot.
  3. `photo`: a photo of the thing (mean over the concept's 20 photos), neutral filler in the text slot.
  Route 3 is what separates meaning from reading: `pixels` and `text` can agree through spelling alone.
- **Read-out:** the hidden state at the last token of the template, at every layer. The template must not
  ask the model to name the word (otherwise late layers hold the answer trivially). The exact template
  is fixed before any result is looked at and written into the report.
- **Concepts and languages:** the Part I set (50 concepts, 1,000 photos) in English, Spanish, Russian
  and Mandarin for anything involving photos. Route agreement (below) uses 500 English words from the
  paper's vocabulary, since word images and text cost nothing.
- **Per layer, each set centered on its own mean (as in Part I):**
  - rank-1 share and median rank for `pixels`→`text`, `pixels`→`photo`, `text`→`photo`, per language;
  - cross-language: `pixels` in Mandarin → `text` in English, and the reverse;
  - route agreement between `pixels` and `text`: shared 10 nearest neighbours and linear CKA, each with
    a shuffled-label baseline (1,000 permutations). These compare similarity structure, not raw
    vectors, which answers the instructor's concern about raw cosine between different feature spaces;
  - logit lens: apply the model's final norm and output layer to the layer's vector; record the rank of
    the first sub-token of the English word and of the Mandarin word. It favours late layers by
    construction, so it is read next to the retrieval curves, never alone.
- **Mandarin question:** for the image of 狗, does "dog" or "狗" rise first in the logit lens, and at
  which layer does `pixels`(狗) meet `text`(dog)?
- **Baselines:** shuffled labels at every layer; the layer-0 (embedding) scores; Part I's DINOv3-H and
  CLIP numbers for `pixels`→`photo` as outside reference.
- **Output:** `results/<user>/core/vlm_layers.csv` (`model, layer, pair, lang, n, top1, median_rank,
  shared_nn, cka, p`), `vlm_logit_lens.csv` (`layer, word, lang, route, rank_en, rank_zh`),
  `vlm_layers.png`, and a section on the results page.
- **New code:** `src/vlm.py` (load, three routes, all-layer hidden states), `src/agreement.py` (shared
  neighbours, CKA, with tests on synthetic data), `scripts/run_vlm.py`.
- **Minimal version for the presentation (built 2026-11-21):** 50 concepts, three routes, four languages, the retrieval
  curves per layer, and the Mandarin logit-lens panel. Route agreement on 500 words goes to the report.
- **Related work to check before citing:** the idea note behind this part names several recent papers on
  where image and text representations meet inside VLMs and on a shared "semantic hub" across languages.
  None of them has been read or verified by us yet. Verify each before it appears in slides or report.

Done when: the per-layer table exists for all four languages with shuffled baselines, and the template
and read-out position are stated in `FINDINGS.md`.

## Polysemy mini-test (small, for the report)

Lecture 8.1: one static vector per word cannot separate senses (bank, mouse). Take class names with two
ImageNet senses or a clear second sense (mouse, crane, bat, tank, pitcher, nail). For each, which sense's
photos is the word image closest to, in DINOv3-H, CLIP and, if Part V is built, the VLM routes?
Output: `polysemy.csv` (`model, word, sense, rank, cosine`).

## V+. Extensions to V (added 2026-11-21, for the report)

All reuse `src/vlm.py` and the Part I data; no training. Each is fixed here before any result is seen.

- **V+1 Conflict test (built 2026-11-22):** render a word onto a photo of a different concept ("dog" on a cat photo), for
  the 50 concepts in English and Mandarin, word-concept pairs drawn at random with a fixed seed. At every
  layer, rank the result against the photo means: is it closer to the written concept or to the pictured
  one? Baselines: the same photos with no word, and with a non-word string of the same length. Output:
  `vlm_conflict.csv` (`layer, lang, readout, n, share_written, share_pictured, p`). About 20 minutes.
  Details fixed 2026-11-22, before the run: one photo per concept, picked with the fixed seed; the
  candidates are the photo means with that photo left out, so no query photo sits inside its own target.
  The word is drawn with the Part I font and size, on a white label box at the bottom centre of the photo.
  One derangement (no concept gets its own word) serves English, Mandarin and both baselines, so in the
  baselines `share_written` is the chance reference. Non-words: random lower-case letters (English) or
  random characters from the 50 Mandarin labels, excluding those of the written and the pictured concept
  (Mandarin), never equal to a label. Extra columns: `condition` (`word`, `nonword`, `none`; `none` has
  no language) and 95% bootstrap intervals for both shares. `p` is the one-sided permutation p for the
  written concept (match gap, as in Part I). Script: `scripts/run_conflict.py`.
- **V+2 Causal test (activation patching):** take the last-token hidden state at layer L from the
  `pixels` run of concept A and write it into the `photo` run of concept B at the same position and
  layer. Record whether the next-token distribution moves from B's name to A's (logit difference of
  the first sub-tokens), for every L. This tests whether the late layers where the routes meet are the
  ones that drive the answer, rather than only correlating with it. Output: `vlm_patching.csv`
  (`layer, lang, n, logit_diff_mean, flip_share`).
- **V+3 Behaviour against representation (built 2026-11-22):** ask the model once per input "What is shown in this
  image? Answer with one word." (greedy decoding). Score the reply against the concept's names. Report
  whether the concepts it names correctly are the ones with a rank-1 hit in the retrieval curves
  (agreement and a 2x2 table per language). Output: `vlm_behaviour.csv` (`lang, route, word, reply,
  correct, hit_rank1`).
  Details fixed 2026-11-22, before the run: languages and routes as in Part V (English, Spanish,
  Russian, Mandarin; `pixels` and `text`), plus `photo` with no language, using the same one photo per
  concept as V+1. The `text` route shows a blank image, so its question is "What does this word name?
  Answer with one word." after the typed word; `photo` gets the question above. `pixels` was meant to
  get it too, but the 3-concept smoke test answered "Word" and "Text" to it, which is true and tests
  nothing. A second smoke test with "What does the word in this image name?" got categories ("Insect"
  for ant). Final questions, fixed before the full run: every route is asked for the English word
  (`ask = english`: `photo` as above, `pixels` "What is the English word for what is written in this
  image?", `text` "What is the English word for this?", each with "Answer with one word."), and word
  images are also asked to read (`ask = read`: "What word is written in this image? Answer with the
  word only."). The 2x2 for `english` scores `correct_en` (English names only, so an untranslated reply
  does not count); for `read` it scores `correct` (any name). Greedy, at
  most 12 new tokens. A reply is correct if, lower-cased and with accents kept, it contains one of the
  concept's names as a whole word (an `s` or `es` plural allowed), or as a substring for Han, kana and
  Arabic: the names are every ImageNet synonym in `data/paper_class_names.tsv` and the concept's word
  in all 7 languages of `data/translations.tsv`, so a reply in any of those languages counts.
  `hit_rank1`: rank 1 among the 50 concepts at the last layer (36), last-token read-out, centered as in
  Part V, for `pixels` against `photo` means, `text` against `photo` means, and the one `photo` against
  the typed English words (`text_en`); all from the saved Part V and V+1 hidden states. Summary
  `vlm_behaviour_summary.csv` (`lang, route, ask, n, correct, hit_rank1, both, only_correct, only_hit,
  neither, agreement, p`), p from Fisher's exact test on the 2x2 table. Script:
  `scripts/run_behaviour.py`.
- **V+4 Rendering robustness (built 2026-11-22):** repeat word image → photos (Part I models and V, best layer only) with 3
  to 4 more fonts, including one handwriting-like font, and with one fixed font size across languages.
  Output: `rendering.csv` (`model, lang, font, size_rule, top1`).
  Details fixed 2026-11-22, before the run: languages English, Spanish, Russian, Mandarin. Fonts:
  `sans` (Noto Sans / Noto Sans SC, the Part I font), `serif` (Noto Serif / Noto Serif SC), `bold`
  (Noto Sans Bold / Noto Sans SC Bold), `hand` (Caveat / Ma Shan Zheng; both cover every character
  used). Size rules: `lang` (Part I sizes: 52 px Latin and Cyrillic, 96 px Mandarin) and `fixed` (64 px
  for every language); either way the renderer still shrinks a word wider than 200 px. Models: the three
  Part I models against their saved photo means, and the VLM at each language's best Part V layer for
  word image → photos (last-token read-out, earliest layer on a tie) against its saved photo means.
  `sans` + `lang` is the Part I setting and must reproduce Part I and Part V numbers. Extra columns:
  `layer` (VLM only), `n`, `ci_low`, `ci_high`, `median_rank`. Script: `scripts/run_rendering.py`.
- **V+5 Confidence intervals (built 2026-11-21):** bootstrap over concepts (1,000 resamples) for every rank-1 share in
  Part I and V; add `ci_low, ci_high` columns to `metrics.csv` and `vlm_layers.csv` and show the
  intervals in the results page tables and plots.

Priority among these: V+5 and V+1 first, then V+3 and V+4, V+2 if time allows.

## F. Fine-tuning the VLM (LoRA, added 2026-11-25, for the report)

Fixed here before any training result or Q15 gate result exists. The plan and its decisions live in
`.ledgers/qwen-lora/PLAN.md` and `DECISIONS.md` (ADR-QL01 to ADR-QL17); this section is the method.

- **Question:** Part V shows Qwen2.5-VL-3B reads Spanish and Russian word images almost perfectly (V+3
  `read` 0.96 to 1.00) but links them to the thing far less well than English or Mandarin. Word image →
  photos, best layer, from `results/ahmetsukrukilic/core/vlm_layers.csv` (last-token read-out): English
  0.90 (layer 34), Mandarin 0.84 (layer 35), Russian 0.50 (layer 36), Spanish 0.48 (layer 36). Can a small
  LoRA fine-tune make a written word in a weak language land on its meaning? Does it transfer to
  languages never trained? Are English and Mandarin kept? Which part of the model carries any gain?
- **Model and code:** `Qwen/Qwen2.5-VL-3B-Instruct`, the Part V model, with LoRA via `peft` in a short
  training loop in this repo (`src/ft_train.py`, `scripts/train_lora.py`). Every input is built with
  `src.vlm.VLM.prompt` and the same 224x224 image handling as `src.vlm.VLM._inputs`. The 7B model is out
  of scope.
- **Languages:** train on Spanish, Russian and Arabic. French and Japanese are held out to test transfer
  (French: close spelling to Spanish; Japanese: a different script). English and Mandarin are never
  trained; they are forgetting checks.
- **Split (no test leakage):** the training pool is the ImageNet-1k classes whose index is not among the
  200 rows of `data/paper_class_names.tsv`. Drop every pool class where any word of any comma-separated
  synonym (lower-cased, split on spaces and hyphens) equals any word of any synonym of the 50 sampled test
  classes. From the rest, hold out 50 classes as `dev` with `SEED`; the remainder are `train`. A training
  row is also dropped when its name in X equals (case-folded) the test concept's word in X in
  `data/translations.tsv`. Output: `data/finetune/split.tsv` (`imagenet_index, wnid, class_name, english,
  role`). A unit test pins both rules.
- **Data:** photos from the ImageNet validation parquet in `.downloads/imagenet_val/` (50 per class),
  referenced by file and row, never copied into the repo. English name = first synonym of the ImageNet
  class name. Name in X: the MUSE `en-{x}` dictionary entry when the English name is one word and MUSE
  lists it; otherwise the course gateway LLM through `src/llm/`, given all synonyms to fix the sense.
  The source is recorded per cell in `data/finetune/names.tsv` (`imagenet_index, english, es, ru, ar,
  source_es, source_ru, source_ar`). A native speaker reviews 30 random rows per language
  (`data/finetune/spot_check.tsv`, `verdict` column) before the final runs.
- **Task, both directions, one chat turn each** (one 224x224 image, one question, one answer; loss only
  on the answer tokens and the end-of-turn token):
  1. Word image in X → English name. Image from `src/render.py` with the V+4 fonts `sans`, `serif`,
     `bold`, `hand` and size rules `lang` and `fixed` (8 images per class per language). Question: V+3's
     `ASK["pixels", "english"]` verbatim, "What is the English word for what is written in this image?
     Answer with one word." Answer: the class's English name.
  2. Photo → name in X. 8 photos per class drawn with `SEED`. Question: "What is this called in
     {Language}? Answer with the name only." Answer: the name in X.
  Per train class: 3 languages x (8 + 8) = 48 examples. Dev classes use the same construction and serve
  only the learning-rate sweep metric (V+3-style reply accuracy on word image → English, es/ru/ar).
  Output: `data/finetune/examples_*.jsonl` (gitignored, regenerable) and
  `data/finetune/dataset_stats.json` (counts per split, language, direction).
- **LoRA runs:** rank 16, alpha 32, dropout 0.05.
  - Run A (language model only): LoRA on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
    down_proj` inside `model.language_model` (36 layers); vision frozen.
  - Run B (vision side): LoRA on `qkv, proj, gate_proj, up_proj, down_proj` inside
    `model.visual.blocks` (32 blocks), and `model.visual.merger` fully trained; language model frozen.
  Modules are targeted by full module path, never by bare name, since the same names occur in the ViT and
  the language model.
- **Training settings and sweep:** AdamW, cosine schedule, 3% warm-up, effective batch 16, 2 epochs.
  Learning-rate sweep {5e-5, 1e-4, 2e-4} per target on seed 0; the best by the dev metric; then seeds 0,
  1, 2. fp16 with loss scaling on V100, bf16 on A100.
- **Stage diagnostic (fixed before Q15 runs):** where is a language's signal lost? The same score at every
  stage, per language (all 7): S0 `visual.patch_embed` output (pixels only, a floor); S1 ViT output
  before the merger (width 1280, mean over the image's 256 patches); S2 merger output (width 2048, mean
  over the image's 64 tokens); S3 LM layers 0 to 36 (the Part V last-token states); S4 the text reply
  (V+3 `read` and `english`). Pairs: word image in X → photo means (meaning), and word image in X →
  English word image of the same concept (agreement across languages). Score: rank-1 share, 95% bootstrap
  interval, centered cosine gap and permutation p, computed with `src.vlm.layer_rows` (each set centered on
  its own mean), plus cosine columns `cos_match`, `cos_other`, `cos_match_raw`, `cos_other_raw`. The
  embeddings come from the shared extraction `src/qwen_states.py` (crosslang-cosine C11). It runs on the
  base model before training (Q15) and on the six adapters after (Q16).
- **Gate (fixed before Q15 runs):** one verdict per trained language (es, ru, ar), by this table:

  | Q15 shows for the language (pair `pixels_photo`) | Verdict |
  |---|---|
  | S1 and S2 near chance (interval includes 0.02) and S3 weak | `train-B`: vision run first; run A is not expected to help |
  | S1 or S2 clearly above chance, S3 at best layer below English by more than the interval | `train-A`: LM run first |
  | S3 best layer within English's interval, only S4 `english` below | `rethink`: the representation is fine, the text output fails; Q09 does not start for this language until a new ADR |
  | Chance at every stage S0–S4 | `drop`: no training for this language; report as a limit |
  | Within English's interval at S1–S4 | `none`: no gap to close; train only as a control if at all |

  Only the runs the verdicts allow are launched: run A if any language is `train-A`, run B if any is
  `train-B`; both if the verdicts differ across languages. A skipped run is reported with its verdict.
- **Evaluation:** the Part V, V+3 and V+1 scripts, unchanged except a `--adapter PATH --tag NAME` option
  that loads and merges the adapter and adds `_{tag}` to every output name. Without the options, outputs
  are byte-identical to before. Part V and V+3 run on all 7 languages for the base model and every
  adapter; V+1 stays English and Mandarin. The 50-concept sample, templates, read-outs and scoring do not
  change.
- **Outside benchmarks:** one multilingual image-text benchmark covering as many of es, ru, ar, fr, ja as
  possible and one English benchmark (forgetting check), each verified to run on Qwen2.5-VL with a known
  evaluation script and licence. Chosen in Q11 before training ends and recorded as a new ADR.
- **Compute:** DTU HPC, LSF (`bsub`), job files in `hpc/`. The Mac runs tiny smoke runs only.
- **Output:** `results/<user>/core/ft_sweep.csv`, `ft_runs.csv`, `ft_compare.csv`, `ft_compare.png`,
  `ft_benchmarks.csv`; adapters in `results/<user>/adapters/` (gitignored).
- **Risks:** names in X are partly machine translations (stated as a limit; native spot check of 30 rows
  per language); one small model, so a case study of that model; 3 seeds only, so small gains may sit
  inside the intervals.

Done when: `ft_compare.csv` and its figure give base vs run A vs run B (mean of 3 seeds, 95% intervals)
for all 7 languages, the outside-benchmark table exists, and `FINDINGS.md` and the results page each have
a section on it. A null or negative result written up honestly counts as done.

## Order and split

0. Follow the priority table at the top of Part II: V first, for the presentation.
1. For A to D: E0 first; they all depend on it. V does not need E0.
2. Then in parallel, one person each: A (plus D1), B, C (plus D2).
3. Each part adds its table to `FINDINGS.md` and one section to the results page (`scripts/build_site.py`).

New code, one module and one script per part, each with tests on synthetic data:
`src/vocab.py` + `scripts/build_vocab.py`, `src/intrinsic.py` + `scripts/run_intrinsic.py`,
`src/translate.py` + `scripts/run_translation.py`, `src/zeroshot.py` + `scripts/run_zeroshot.py`,
`src/why.py` + `scripts/run_why.py`, and for V `src/vlm.py`, `src/agreement.py`, `scripts/run_vlm.py`.
`src/embed.py` gains an option to return every block's class token.

Compute, Apple Silicon: E0 about 40 minutes once; A, B and D1 under 5 minutes each from the cache; C about
12 minutes; D2 about 15 minutes. V: a 7.5 GB download, then an estimated 10 to 20 minutes for the minimal version (to be
measured in the smoke test). No training of any neural network.

## Risks and fallbacks

- **Vision vectors may score near zero on WordSim-353** (the paper found synonyms weak). Report it; A3
  and B do not depend on it.
- **Translation may be explained by spelling.** The form-only translator and the "below 0.5" split are
  there to show exactly that; Russian is the clean case.
- **Dictionary coverage for the 200 class names may be low** in some languages. Report coverage and run C
  on the covered subset.
- **The VLM may not run here**, or may not expose every layer. The smoke test settles it in under half
  an hour; fallback is another small open VLM, or presenting Part I plus B.
- **V may only show that a VLM can read**, which is known. The photo route and the per-layer curves are
  what make it more than that; if `pixels`→`photo` never beats the shuffled baseline, say so.
- **One small model.** V is a case study of that model, not of VLMs in general.
- **Time.** See the priority table. Minimum for the presentation: Part I plus minimal V.

## Out of scope

- Training or fine-tuning any model, except the LoRA fine-tune of Part F. The diffusion pictures stay an 8-concept illustration.
- Sentences, grammar, or anything beyond single words.
- The paper's full rendering protocol (photo backgrounds, control images).
- Comparing hidden states across different models. Part V stays inside one VLM, as the instructor advised.
- Fine-tuning the VLM beyond Part F (no full fine-tuning, no other VLM).
