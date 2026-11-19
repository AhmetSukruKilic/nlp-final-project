# Project Context

## Task & Motivation

**Category:** Category 8 (Reproduction and Extension) & Category 6 (Multimodal / Grounded NLP)

Recent findings by Gjølbye et al. (2026) demonstrate that self-supervised Vision Transformers (ViTs) pre-trained solely on uncaptioned natural images (e.g., DINOv2; Oquab et al. 2023) induce well-structured semantic vector spaces when words are presented as rendered pixel grids:

    v_Berlin - v_Germany + v_France ≈ v_Paris

Existing evaluations focus on alphabetic scripts where character morphology correlates weakly with lexical meaning. In logographic systems such as Chinese, characters frequently share semantic components (radicals, e.g., semantic indicators for liquids or animals), introducing a confound between visual stroke similarity and conceptual semantics.

We propose to reproduce the core findings of Gjølbye et al. (2026) on English benchmarks and extend the framework to Chinese characters to test two hypotheses:

1. **Form vs. Meaning Disentanglement:** Does DINOv2 capture distributional semantics across logograms, or does its representation degenerate into clustering based on shallow sub-stroke (radical) similarity?
2. **Zero-Shot Cross-Lingual Alignment:** Without multilingual text supervision, do visual embeddings of translation equivalents (e.g., rendered "dog" and "gou") project into mutually close latent neighborhoods?

## Datasets & Data-Processing Plan

- **English Benchmarks:** WordSim-353 (Finkelstein et al. 2001) and the Google Analogy Dataset (Mikolov et al. 2013).
- **Chinese Benchmarks:** Chinese WordSim-240 (Wang et al. 2011).
- **Cross-Lingual Pairs:** 250 translation noun pairs extracted from the FLORES-200 dictionary (NLLB Team 2022).

**Rendering Pipeline:** Words are rendered via Python (Pillow) as 224×224×3 RGB images (black glyphs centered on a white canvas; Helvetica for Latin, Noto Sans CJK SC for Chinese). A ViT with patch size P=14 processes each image into 16×16=256 spatial tokens. Embeddings v ∈ ℝ^d are extracted from both the final [CLS] token and mean-pooled patch tokens.

## Methods & Baselines to Compare

All experiments run in inference mode on frozen pre-trained weights:

- **Target Models:** DINOv2 (dinov2_vits14, dinov2_vitb14, dinov2_vitl14) (Oquab et al. 2023).
- **Lower Visual Baselines:** Raw pixel correlation and Structural Similarity Index Measure (SSIM) on character bitmaps to establish the visual confound threshold.
- **Alternative Objective Baseline:** Masked Autoencoder (MAE; He et al. 2022) to test whether a pixel-reconstruction loss induces comparable semantic geometry to self-distillation.
- **Supervised Upper Bound:** CLIP ViT-B/16 (Radford et al. 2021), trained with explicit contrastive image-text supervision.

## Evaluation Metrics & Analysis Plan

Pairwise similarity is computed via cosine similarity:

    S_C(w_i, w_j) = (v_i · v_j) / (||v_i||_2 * ||v_j||_2)

Model similarities are compared against human similarity ratings Y using Spearman's rank correlation ρ:

    ρ = 1 - (6 * Σd_i²) / (n(n² - 1))

To disentangle semantic relatedness from visual stroke similarity, we compute the partial rank correlation r_XY·Z controlling for visual similarity Z (SSIM and radical overlap):

    r_XY·Z = (r_XY - r_XZ * r_YZ) / sqrt((1 - r_XZ²)(1 - r_YZ²))

## Computational Feasibility & Risk Fallbacks

**Feasibility:** The project requires zero weight updates. Feature extraction across all benchmark pairs requires under two minutes on an Apple Silicon GPU (MPS) or a Google Colab T4 instance (<2GB VRAM).

**Risks & Fallback:** If DINOv2 representations for Chinese characters collapse entirely to visual stroke similarity (r_XY·Z → 0), this negative result will be analyzed as the empirical boundary of self-supervised visual pre-training on non-alphabetic writing systems.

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
  url           = {https://arxiv.org/abs/2610.13252}
}

@article{oquab2023dinov2,
  author        = {Oquab, Maxime and Darcet, Timothée and Moutakanni, Théo and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and others},
  title         = {Dinov2: Learning robust visual features without supervision},
  journal       = {arXiv preprint arXiv:2304.07193},
  year          = {2023}
}

@article{finkelstein2001wordsim,
  author        = {Finkelstein, Lev and Gabrilovich, Evgeniy and Matias, Yossi and Rivlin, Ehud and Solan, Zach and Wolf, Lior and Ruppin, Eytan},
  title         = {Placing search in context: The concept based engine},
  journal       = {ACM Transactions on Information Systems},
  volume        = {20},
  number        = {1},
  pages         = {116--132},
  year          = {2002}
}

@inproceedings{mikolov2013efficient,
  author        = {Mikolov, Tomas and Chen, Kai and Corrado, Greg and Dean, Jeffrey},
  title         = {Efficient estimation of word representations in vector space},
  booktitle     = {ICLR Workshop Papers},
  year          = {2013}
}

@inproceedings{wang2011wordsim240,
  author        = {Wang, Peng and Li, Shuang and Zhou, Guodong},
  title         = {Evaluating Chinese Word Similarity Using Semantic Web Resources},
  booktitle     = {Proceedings of the 5th International Joint Conference on Natural Language Processing},
  pages         = {891--899},
  year          = {2011}
}

@inproceedings{he2022masked,
  author        = {He, Kaiming and Chen, Xinlei and Xie, Saining and Li, Yanghao and Dollár, Piotr and Girshick, Ross},
  title         = {Masked autoencoders are scalable vision learners},
  booktitle     = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages         = {16000--16009},
  year          = {2022}
}

@inproceedings{radford2021clip,
  author        = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  title         = {Learning transferable visual models from natural language supervision},
  booktitle     = {International Conference on Machine Learning},
  pages         = {8748--8763},
  year          = {2021}
}

@article{nllb2022flores,
  author        = {{NLLB Team} and Costa-jussà, Marta R. and Cross, James and Çelebi, Onur and Elbayad, Maha and Heafield, Kenneth and Heffernan, Kevin and Kalbassi, Elahe and Lam, Janice and Licht, Daniel and others},
  title         = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  journal       = {arXiv preprint arXiv:2207.04672},
  year          = {2022}
}
```
