# Text-rate experiment — PLAN (Architecture)

Written once (2026-12-21). Amend only via a new `DECISIONS.md` ADR-TR entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

The paper's Part I shows that DINOv3-H, trained on images only with no captions, matches written words to
photos of the right object. Our explanation is that words are printed inside many training photos
(labels, signs, packaging), so the model learns the link from pixels alone. Today that is a correlation.
After this initiative we have a controlled test: models trained from random weights on photos where the
class word is pasted in at a fixed rate (0, 5, 20, 50%), and the measured word-image accuracy at each rate.
If accuracy rises with the rate, text inside photos is enough to link words and objects without captions.

## The invariant this initiative must not weaken

> Every model starts from random weights and never sees an evaluation photo, an evaluation font, or a
> Russian word, so any word reading it shows can only come from the English words pasted into its
> training photos.

No pretrained weights are loaded anywhere (`torchvision ... weights=None`, `timm ... pretrained=False`).
Training photos come from the ImageNet train split, evaluation photos from the validation split. Unseen
test fonts (NotoSerif, Caveat), Russian words and scrambled English words appear only in evaluation. This initiative does not touch
the paper's Part I code (`scripts/run_core.py`, `src/embed.py`, `src/render.py`, `src/compare.py`) or any
existing result file; it only calls them.

## Topology

```
Colab Pro (A100/L4)                                   Mac (this repo)
─────────────────────                                 ─────────────────────────────
notebooks/textrate_colab.ipynb                        scripts/textrate_summary.py
  │ git clone (public repo, branch feature/text-rate)   reads results/<user>/textrate/runs/*
  │ bash scripts/fetch_fonts.sh                         writes textrate_metrics.csv,
  │ python -m scripts.textrate_fetch                    textrate_gate.csv, textrate_trend.png
  │   HF benjamin-paine/imagenet-1k-256x256
  │   only train shards holding the 10 classes (sorted by label, ADR-TR15; deleted after read)
  │   2 val shards
  │   -> /content/textrate_data/{train,val}.npz
  │ python -m scripts.textrate_train --arch --train --rate --seed
  │   checkpoints -> Google Drive (resume)
  │   per-run CSV + meta JSON -> Drive and results/<user>/textrate/runs/
  └ optional: git push results to feature/text-rate ──▶ git pull on the Mac
```

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| TR01 | Classes | 10 of the paper's 50, drawn with seed 0: accordion, acorn, backpack, bikini, castle, crib, jay, leopard, pelican, scorpion | No hand-picking; Russian translations and ImageNet indices already exist |
| TR02 | Training data | ImageNet train split, all train photos of the 10 classes (about 1,300 each); eval photos = all 50 val photos per class | Train and eval never overlap |
| TR03 | Model | ResNet-18 from random init, 224 px, supervised, 10-way head | Learns well from 13k photos; no pretrained weights that already saw text |
| TR04 | Text rates and seeds | 0, 5, 20, 50% × seeds 0, 1, 2 = 12 runs | Four-point trend; seeds show the spread |
| TR05 | Pasting | Fixed photo subset per (rate, seed); font, size, position, colour redrawn each time; pasted after crop and flip | Readable text, varied enough not to memorise one pattern |
| TR06 | Fonts | Train: NotoSans Regular and Bold. Test: those plus unseen NotoSerif Regular and Caveat | Unseen fonts separate reading from template matching |
| TR07 | Languages | Paste English only; test English and Russian; Russian look-alike split by transliteration | Russian is a built-in never-seen control |
| TR08 | Metric | Main: rank-1 by centered cosine on penultimate features vs class-mean val photos (`src/compare.py`). Second: head accuracy on word images | Paper's method; carries over to SimCLR |
| TR09 | Word images | 10 classes × 4 fonts × 3 sizes per language, black on white, `src.render.render_word`; ranked in sets of 10; bootstrap over classes | 10 trials alone are too coarse |
| TR10 | Baseline | Each architecture measured untrained (random weights, seeds 0–2) with the same eval | The floor, like the paper's untrained ViT-B |
| TR11 | Gate for T06/T07 (gates nothing since TR17; main test) | English rank-1 at 50% beats 0% in all 3 seeds, and the class-bootstrap 95% interval of the 50%−0% difference excludes 0 | Fixed before any result |
| TR12 | Compute | All training on Colab Pro; checkpoints to Drive with resume; CSVs back via Drive or a push to `feature/text-rate` | Owner's choice; Mac stays free |
| TR13 | Hyperparameters | Fixed in DECISIONS before runs; only photo accuracy of the 0% run may guide a change, never word-image numbers | Prevents tuning toward the hypothesis |
| TR14 | Second control | Scrambled English (`en_scr`, letters shuffled, no letter in place), never pasted | Separates whole-word reading from matching letter shapes |
| TR15 | Train shards | Locate the classes' shards from parquet footers; `--per-class N` for smoke | Train shards are sorted by label |
| TR16 | Part B compute | r20 × 3 on the Mac (MPS, fp32, `--workers 0`); A and C on Colab — narrowed by TR18 | Colab allowed one GPU session |
| TR17 | Follow-ups | T06 ViT-Small and T07 SimCLR retired; TR11 kept as the main test, gates nothing | Owner: skip ViT and SimCLR; runs cost more than planned |
| TR18 | r20 split | r20-s0 on the Mac; r20-s1, s2 on Colab — notebook mechanics replaced by TR19 | Mac about 85 min per run; owner has Colab time |
| TR19 | Last runs | One notebook; skips runs with a json on Drive or committed; trains the rest `PARALLEL` at once | 11 of 15 done over two Drives; owner asked for one parallel notebook |

## Core mechanic: one run

1. Load `train.npz` (uint8 256×256 photos, labels) and `val.npz` (50 per class) into RAM.
2. For `(rate, seed)`: in each class pick `round(rate × n_class)` photos with
   `np.random.default_rng(seed)`; only those ever get text.
3. Each training step: random-resized crop to 224 and horizontal flip; then, if the photo is in the text
   subset, paste its English class word with `src.textrate.paste_word` (fresh random appearance).
4. Train (supervised: cross-entropy on the 10 labels; SimCLR in T07: two views, NT-Xent).
5. Eval: penultimate features of the 500 val photos (center crop) → 10 class means. Features of the
   360 word images (3 test languages en, ru, en_scr × 4 fonts × 3 sizes × 10 words). For each (lang, font, size) set of 10,
   `similarity(words, class_means, centered=True)` → `correct_ranks` → hit = rank 1. Head prediction for
   each word image and val photo (supervised only).
6. Write one CSV row per word image and one meta JSON per run.

## Phasing / task clusters (see STATE.md ledger)

1. Building blocks (T01 data prep, T02 paste and word images) — run in parallel
2. Training (T03 train/eval script, T04 Colab notebook)
3. Main result (T05 untrained baseline + 12-run grid + summary + gate)
4. Gated follow-ups (T06 ViT-Small, T07 SimCLR) — retired, ADR-TR17
5. Write-up (T08)

## Out of scope (post-initiative)

- The OCR plan `.ledgers/plans/ocr-text-in-photos.md` (separate, correlational).
- Pasting Russian or any other language; more than 10 classes; DINO-style training.
- Any change to the paper's 50-concept sample, `data/translations.tsv`, `data/photos/manifest.json`,
  `N_CONCEPTS` / `SAMPLE_SEED`, or existing result files.
- Slides and the Overleaf paper text (T08 writes FINDINGS only; whether it enters the paper is a team call).
- Committing ImageNet pixels, checkpoints or npz files.
