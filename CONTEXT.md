# Project Context

## Task & Motivation

**Category:** Category 8 (Reproduction and Extension) & Category 6 (Multimodal / Grounded NLP)

Gjølbye et al. (2026) show that self-supervised Vision Transformers trained only on uncaptioned images can organize *rendered words* by meaning. The effect is specific to scale and training recipe: the two largest DINOv3 models (DINOv3-H and DINOv3-7B; Siméoni et al. 2025) group nouns by semantic domain, retrieve country-capital and synonym partners, and show consistent capital offsets, performing comparably to the language-supervised CLIP-B on several measures. DINOv3-L shows a weaker version of the same structure. DINOv3-B, DINOv2-B/L/G (Oquab et al. 2023), MAE-B/L/H and Web-DINO-1B perform on par with an untrained ViT-B, so their word similarity is mostly visual.

The paper tests only English (1,481 lowercase words and names, 3 to 10 letters, plus 80 pseudowords). In alphabetic scripts, spelling carries little information about meaning. In Chinese, characters often share a semantic component (radical) with related characters (e.g. 狗 and 猫 both carry the animal radical 犭), so visual similarity and meaning are confounded by construction. A model could look "semantic" on Chinese simply by grouping shared strokes.

We reproduce the paper's protocol at small scale on English and extend it to Chinese characters to test:

1. **Reproduction:** At our scale, does DINOv3-H show above-baseline meaning structure on English words, while DINOv2-B stays at the untrained-ViT level and CLIP-B is strong?
2. **Form vs. meaning in Chinese:** Does DINOv3-H's similarity between Chinese characters track meaning beyond visual form, i.e. does the semantic-relation correlation survive a partial correlation that controls for glyph similarity (SSIM) and shared radical?
3. **Cross-lingual alignment (stretch):** Without multilingual text supervision, do directions of translation equivalents (rendered "dog" and "狗") fall in each other's top-10 neighborhoods?

## Datasets & Data-Processing Plan

- **English vocabulary (265 words):** hand-built in the paper's style: synonym, antonym, singular/plural, country/capital and one-edit pairs; three noun categories (animal, body part, plant); 20 pseudowords. The paper's benchmarks are its own relation lists, not WordSim-353 or the Google analogy set, so we use the same kind of lists.
- **Chinese vocabulary (117 single characters):** synonym and antonym pairs, three noun categories, and per-category *decoys* that share the category's radical but not its meaning (e.g. characters with 犭 that are not animals). English translations are attached for the cross-lingual stretch.
- **Rendering (paper protocol, reduced):** each word is drawn onto natural photographs (12 Imagenette/ImageNet validation images screened for visible text) under 8 typographic settings (2 fonts x 2 sizes x 2 color schemes, white or black fill with contrasting stroke, jittered position). Each word image has a matched control with the same background, position and colors, where the glyph region is replaced by a Fourier phase-randomized texture. Noto Sans/Serif for Latin, Noto Sans/Serif SC for Chinese.
- **Visual-form measures (Chinese and English):** SSIM between clean glyph bitmaps, and same-Kangxi-radical from Unihan `kRSUnicode`.

## Methods & Baselines to Compare

All models are frozen; inference only. Following the paper, each image is represented by the final-block class token *before* the final layer norm, with no projection head. A word's direction is the mean of (word embedding minus control embedding) over all backgrounds and settings, centered over the vocabulary.

- **Main self-supervised model:** DINOv3-H (`dinov3-vith16plus`), the smallest model for which the paper reports meaning structure. DINOv3-7B is out of reach for local compute.
- **Scale reference:** DINOv3-L (weaker structure in the paper).
- **Negative control:** DINOv2-B, which the paper places at the untrained level.
- **Language-supervised reference:** CLIP ViT-B/16 (Radford et al. 2021). It is a comparison point, not an upper bound: the paper finds DINOv3-H and 7B comparable to it on several measures.
- **Untrained baseline:** randomly initialized ViT-B/16, the paper's reference for "above chance".

## Evaluation Metrics & Analysis Plan

Similarity is cosine similarity between centered directions. Following the paper:

- **Top-10 partner retrieval** per relation (both directions of each pair), chance 10/(|V|-1).
- **Neighbor purity** per category: the share of a word's 10 nearest neighbors in the same category. Pseudoword intrusion for English, radical-decoy intrusion for Chinese.
- **Statistics:** one-sided permutation tests that shuffle word labels within word-length terciles (2,000 permutations); binomial standard errors for retrieval and 80%-subset standard errors for purity; a score counts as above baseline when it exceeds the untrained ViT-B by more than twice the standard error of the difference.

**Form vs. meaning (extension).** Over all character pairs, X = semantic relation (synonym, antonym or same category), Y = model similarity, Z = visual similarity (SSIM, same radical). We compute the partial Spearman correlation

    r_XY·Z = (r_XY - r_XZ * r_YZ) / sqrt((1 - r_XZ²)(1 - r_YZ²))

(with several controls: correlation of rank residuals), and test it with a Mantel-style permutation of word labels, since pairs are not independent. If r_XY is significant but r_XY·Z is not, the apparent semantics is explained by form; if r_XY·Z stays significant, the model encodes meaning beyond the measured form. The same analysis on English serves as a comparison.

## Computational Feasibility & Risk Fallbacks

**Feasibility:** No weight updates. Each word needs 96 word images and 96 controls. On an Apple M4 Pro (48 GB, MPS), a ViT-B processes the 265 English words in about 12 to 15 minutes. DINOv3-H costs roughly 10x per image, about 2 to 3 hours for English and 1 hour for Chinese. A pilot (10 words, 2 backgrounds) checks rendering, controls, determinism and throughput before full runs.

**Risks & Fallbacks:** If DINOv3-H is too slow, reduce to 8 backgrounds (64 samples per word) and report it. If DINOv3-H shows no English structure at our reduced scale, we report the reproduction as failed at this scale and still run the Chinese form analysis on all models. If Chinese similarity is fully explained by form (r_XY·Z near 0), that is reported as the empirical boundary of image-only training on a logographic script.

**Not reproduced:** the paper's 1,561-item vocabulary, 96 backgrounds x 24 typographic settings, DINOv3-7B, MAE, Web-DINO, SigLIP2, and the depth and word-class analyses. The original proposal's WordSim-353, Google analogy, Chinese WordSim-240 and vector-arithmetic analyses are dropped because they are not the paper's protocol.

## Instructor Feedback (initial)

> A very interesting application. You need to pay attention to the character/word distinction and translation-pair construction. You can first validate the dataset and memory estimates in a small pilot to estimate the feasibility of the framework.

## Instructor Feedback (follow-up, from Lequan)

> Dear Ahmet,
>
> Sorry for the late reply.
>
> 1. This topic is very interesting and aligns well with the scope of the course.
>
> 2. You can compare VLMs and LLMs. However, since the features from two different LLMs or VLMs are not identical, cosine similarity may not be very meaningful in this context. I suggest using the same VLM for the comparison (for example, you could input a blank image when you only want to process text).
>
> 3. Keep in mind that LLM and VLM hidden features may not be natively interpretable, so cosine similarity might not perform as expected. High-level features in these models may not capture semantic similarity in the same way traditional word embeddings do. Regardless, attempting to visualize and understand VLM and LLM hidden features is a compelling topic to explore.
>
> Best,
> Lequan

## Bibliography

```bibtex
@article{gjoelbye2026,
  author        = {Gjølbye, Anders and Mason, Sebastian Ray and Frank, Stella and Hansen, Lars Kai},
  title         = {Vision Transformers Learn Word Meaning from Images Alone},
  journal       = {arXiv preprint arXiv:2610.13252},
  year          = {2026},
  eprint        = {2610.13252},
  archiveprefix = {arXiv},
  primaryclass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.13252},
  note          = {Code: https://github.com/gjoelbye/vision-word-semantics}
}

@article{simeoni2025dinov3,
  author        = {Siméoni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Michaël and others},
  title         = {DINOv3},
  journal       = {arXiv preprint arXiv:2508.10104},
  year          = {2025}
}

@article{oquab2023dinov2,
  author        = {Oquab, Maxime and Darcet, Timothée and Moutakanni, Théo and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and others},
  title         = {Dinov2: Learning robust visual features without supervision},
  journal       = {arXiv preprint arXiv:2304.07193},
  year          = {2023}
}

@inproceedings{radford2021clip,
  author        = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  title         = {Learning transferable visual models from natural language supervision},
  booktitle     = {International Conference on Machine Learning},
  pages         = {8748--8763},
  year          = {2021}
}
```
