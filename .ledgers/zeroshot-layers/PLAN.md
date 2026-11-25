# Zero-shot classification and layer-by-layer reading — PLAN (Architecture)

Written once. Amend only via a new `DECISIONS.md` ADR-ZL entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

Part I showed that DINOv3-H puts a rendered word near photos of the thing (English 0.70 rank-1 among 50,
Spanish 0.42, French 0.24, Russian 0.30). This initiative builds two parts of `SPEC.md` Part II on top of
that. **D2 (where in the network):** the same Part I test at every transformer block of the three models,
so the results page shows at which block a word image starts to land on its photos, and where form (word
against the English word) and meaning (word against photos) come apart. **C (classifying photos from a
written label):** the 200 class names, rendered as images in English, Spanish, French and Russian, used as
a zero-shot classifier over 4,000 ImageNet validation photos, scored with classification metrics
(top-1, top-5, MRR, macro P/R/F1) and retrieval metrics (mAP, P@10), against CLIP used the normal way.

## The invariant this initiative must not weaken

> Part I's inputs and numbers stay exactly as they are: `data/photos/manifest.json`, `N_CONCEPTS`,
> `SAMPLE_SEED`, `data/paper_class_names.tsv` and every existing caller of `src/embed.py` produce the same
> bytes as on `main` at `e30ecd4`.

D2 adds an option to `src/embed.py` whose default is off (ADR-ZL02); its last block must reproduce
`metrics.csv` (a built-in check). C never writes into `data/photos/`; its 200-class photo list is a
separate manifest and its pixels are read from the parquet at run time, never written to disk (ADR-ZL03).
No test photo or test class is used for centering (ADR-ZL04). No hand translation: labels come only from
MUSE (ADR-ZL06). Parts V, V+, the Qwen LoRA work and the diffusion decode are not touched.

## Topology

```
 D2 (no outside dependency, starts now)
 ───────────────────────────────────────
 data/photos (Part I, 50 x 20) ─┐
 data/translations.tsv (7 lang)─┼─► src/embed.Encoder(..., every_block=True)  (Z01)
                                │        (N, blocks, D) class tokens, pre-norm
                                └─► scripts/run_layers.py + src/layers.py      (Z02)
                                        └─► results/<user>/core/layers.csv, layers_<model>.png
                                        └─► results/<user>/embeddings/layers_<model>.npz (gitignored)
                                    scripts/build_site.py + FINDINGS.md        (Z03)

 C (needs word-vectors E0 for MUSE; everything else starts now)
 ──────────────────────────────────────────────────────────────
 .downloads/imagenet_val/*.parquet ─► scripts/build_zeroshot_photos.py (Z05)
                                        └─► data/zeroshot/manifest.json (committed; rows only, no pixels)
 word-vectors E0: src/vocab.load_muse ─► scripts/build_zeroshot_labels.py (Z06)
   .downloads/muse/en-{es,fr,ru}.txt     └─► data/zeroshot/labels.tsv (committed)
 src/zeroshot.py metrics (Z04)  ─┐
 SPEC.md C details fixed (Z07) ──┼─► scripts/run_zeroshot.py (Z08)
                                 │     dinov3_h, clip_b16, untrained_vitb on rendered labels
                                 │     + CLIPModel text encoder "a photo of a {name}."
                                 └─► results/<user>/core/zeroshot.csv, zeroshot_per_class.csv, zeroshot_labels.csv
                                     scripts/build_site.py + FINDINGS.md        (Z09)
```

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| ADR-ZL01 | Where D2's code lives | Own `src/layers.py` + `scripts/run_layers.py`, not SPEC's shared `src/why.py` | D1 (`src/why.py`) belongs to the word-vectors side; one file, two owners would block parallel work |
| ADR-ZL02 | How `src/embed.py` returns every block | Keyword `every_block=False` on `Encoder.__call__`; `True` returns `(N, blocks, D)` pre-norm class tokens; hooks live only during that call | Every existing call stays byte-for-byte the same; last block equals today's embedding |
| ADR-ZL03 | 200-class photos without touching the shared manifest | `data/zeroshot/manifest.json` (rows only); pixels read from the parquet at run time, never saved | Shared-input rule; no `.gitignore` edit needed; no ImageNet pixels on disk outside `.downloads/` |
| ADR-ZL04 | Photo centering set (proposed) | Bridge recipe (first 5 val photos per class) over the 800 ImageNet classes outside all 200 paper names: 4,000 photos | SPEC's literal 4,750 bridge photos contain 750 of C's test photos |
| ADR-ZL05 | Candidate set, label centering, metric conventions (proposed) | Per language: only covered classes are candidates (labels and photos); labels centered on that language's covered labels; English also scored on each language's covered subset; ties count for the correct class; never-predicted class has precision 0 | SPEC's "run C on the covered subset", made exact and comparable |
| ADR-ZL06 | Which MUSE word becomes the label (proposed) | Full `en-{l}.txt`; first target in file order for the class's `word`; absent = not covered | No hand choice; deterministic |
| ADR-ZL07 | CLIP text-encoder baseline (proposed) | `CLIPModel` openai/clip-vit-base-patch16, projected features, raw cosine, English prompt `"a photo of a {name}."`, English names only | "The normal way" of CLIP zero-shot |
| ADR-ZL08 | Interface needed from word-vectors E0 | `src.vocab.load_muse(src, tgt, split="full") -> dict[str, list[str]]` and files `.downloads/muse/{src}-{tgt}[.0-5000|.5000-6500].txt`, incl. full `en-es`, `en-fr`, `en-ru` — **to reconcile with word-vectors' E0 contract before Z06 starts** | C needs only English→X for 200 words |

## Data and output contract

D2 (Z02):
- `results/<user>/core/layers.csv`: one row per model x block x pair. Columns, in order:
  `model, block, pair, top1, lang, against, n, ci_low, ci_high, median_rank`. SPEC's four columns come
  first; the rest are the Part I/V+5 conventions. `block` is 1-based: 1 = output of the first transformer
  block, `L` = output of the last (DINOv3-H 32, CLIP-B/16 12, untrained ViT-B 12). No block 0 (SPEC: "after
  every transformer block"). Pairs as Part I: `<lang>_photo` for all 7 languages and `<lang>_en` for the 6
  non-English ones, centered cosine, candidates = the 50 concepts, `n = 50`, chance 0.02.
- Check built into Z02: the rows with `block == L` equal `metrics.csv`'s centered `top1` for the same model
  and pair to 2 decimals.
- `results/<user>/core/layers_<model>.png`: two panels (word → photos, 7 languages; word → English word,
  6 languages), x = block, y = rank-1 share, shaded 95% interval, chance line.
- Cache `results/<user>/embeddings/layers_<model>.npz` (gitignored): `words`, `photo` (50, L, D) mean over
  each concept's 20 photos, one `(50, L, D)` array per language.

C (Z05, Z06, Z08):
- `data/zeroshot/manifest.json` (committed, text): `source`, `split_files`, `crop`, `test` =
  `{word: [{"file", "row"}...20]}` for the 200 paper classes in `load_class_names()` order, `centering` =
  `{imagenet_index: [{"file", "row"}...5]}` for the 800 other classes. Rule as `scripts/fetch_photos.py`:
  first N rows of the class in file order. For the 50 Part I classes the 20 rows equal
  `data/photos/manifest.json`'s.
- `data/zeroshot/labels.tsv` (committed): `word, imagenet_index, en, es, fr, ru, spelling_es, spelling_fr,
  spelling_ru` (empty cell = not covered; spelling = `src.spelling.spelling_similarity` to `word`).
- `results/<user>/core/zeroshot.csv`: SPEC's columns `model, label_lang, label_kind, direction, n, top1,
  top5, mrr, macro_p, macro_r, macro_f1, map, p_at_10`, then `classes, n_classes, chance_top1`.
  `label_kind` ∈ {`rendered`, `clip_text`}; `direction` ∈ {`photo_to_label`, `label_to_photo`};
  classification columns empty on `label_to_photo` rows and vice versa; `classes` = `all` or
  `covered_<l>`; `n` = number of queries (photos or labels).
- `results/<user>/core/zeroshot_per_class.csv`: `model, label_lang, label_kind, classes, word, precision,
  recall, f1, top_confusion` (the label most often given to this class's photos when wrong).
- `results/<user>/core/zeroshot_labels.csv`: coverage per language (`label_lang, n_classes, coverage`).
- Caches (gitignored, `results/<user>/embeddings/`): `zeroshot_<model>.npz` (test photos, labels per
  language), `zeroshot_center_<model>.npz` (centering photos), `zeroshot_clip_text.npz`.

## Metrics (C), fixed here and in SPEC by Z07

S = cosine between centered photo vectors (minus the centering-set mean) and centered label vectors
(minus the mean of that language's candidate labels). For `clip_text`, S = raw cosine of CLIP's projected
image and text features (ADR-ZL07).
- Photo → label: rank of the true label among the candidate labels (`(S > S_true).sum() + 1`, ties count
  for the correct class, as `src.compare.correct_ranks`). top1, top5, MRR = mean of 1/rank. Prediction =
  argmax; per class precision, recall, F1; macro = unweighted mean over candidate classes; a class never
  predicted has precision 0 and F1 0.
- Label → photo: rank all candidate photos for each label; average precision with the class's 20 photos
  relevant; mAP = mean over labels; P@10 = share of the 10 best photos that are the class's.
- No new dependency: numpy only (scikit-learn is not installed).

## Phasing / task clusters (see STATE.md ledger)

0. D2 (Z01–Z03): embed option, layer run, write-up. Starts now; no outside dependency.
1. C groundwork (Z04–Z05): metrics module, photo manifest. Start now, parallel with D2.
2. C labels and method (Z06–Z07): MUSE labels (waits for word-vectors E0), SPEC details (waits for owner
   to confirm ADR-ZL04 to ZL07).
3. C run and write-up (Z08–Z09).

## Out of scope (post-initiative)

- D1 (logistic regression on which words are read): word-vectors side, with `src/why.py`.
- E0, A, B: the word-vectors ledger.
- Ranking among all 1,000 ImageNet classes (SPEC Part I "Parked").
- Hand translations or LLM translations for uncovered class names; Arabic, Japanese, Mandarin labels in C.
- CLIP's text encoder with non-English names or non-English prompts (Backlog).
- Prompt ensembles for CLIP (80-template style), or any training.
- Per-block (D2) analysis of C, or of the 1,000-photo nearest-photo figures.
- Any photo contact sheet in C (would need `results/*/core/nearest/`); per-class F1 is the error analysis.
- Changing `data/photos/manifest.json`, `N_CONCEPTS`, `SAMPLE_SEED`, `scripts/fetch_photos.py`,
  `scripts/generate.py`, `src/vlm.py`.
