# Diffusion decode of word images

Context for teammates. Branch: `feature/nn-diffusion-decode`, cut from the nearest-neighbour work
(`scripts/nn_examples.py`) and merged with `origin/main` at 2d9211a.

## Goal

`scripts/nn_examples.py` shows, for each language, words that DINOv3-H gets right and wrong at rank 1,
next to their nearest ImageNet photos. This adds one more picture per word: an image drawn from the
word image's embedding by a diffusion decoder. The question is "what does the model think this word
looks like?"

The obvious test: for a word the model gets wrong (Spanish "tejón", badger, whose nearest photos are all
wool), does the drawn picture look like the true concept, like the wrongly picked concept, or like
neither?

## Method

All of it reuses `scripts/generate.py` (the 8-concept pilot). Nothing new is trained.

1. **Word direction.** Take the word image's DINOv3-H embedding and subtract the mean embedding of all
   50 tested words in the same language. This removes "black text on white" and keeps what is specific
   to the word.
2. **Bridge.** A ridge regression maps DINOv3-H space into the image-embedding space of CLIP ViT-L/14,
   which is what the decoder reads. It is fitted on 5 photos from each of the 950 ImageNet classes that
   are NOT among the 50 tested ones (4,750 photos). It never sees a word image or a tested class. The
   ridge strength is picked on a held-out 10% of those photos; the held-out cosine is reported.
3. **Scale.** The direction is set to unit length (one typical centered photo), mapped, then rescaled
   to the typical norm of a decoder embedding and shifted by the decoder mean.
4. **Decoder.** Stable unCLIP small (`sd2-community/stable-diffusion-2-1-unclip-small`), used as is, with
   an empty text prompt, noise level 0, 20 steps, 512 px, one fixed seed (`SEED` in `src/config.py`).
5. **Scoring.** An independent supervised classifier, ConvNeXt-Tiny (`convnext_tiny.fb_in1k`), labels
   each picture. Its label is restricted to the 50 tested concepts. For each word the label is sorted
   into "true" (the word's own concept), "pick" (the concept DINOv3-H chose at rank 1) or "neither".
6. **Ceiling.** The mean photo embedding of each of the 50 concepts goes through the same bridge and
   decoder. If those pictures are not recognised either, the bridge or decoder is the bottleneck, not
   the word embeddings.

Shares come with 95% bootstrap intervals over words (`src/compare.py` `bootstrap_ci`). Two chance
levels: 1/50, and the classifier's own label frequencies over all word decodes (fairer when the
decoder favours a few hub classes).

## Files

| file | what |
|---|---|
| `scripts/nn_decode.py` | the run: words from `nn_examples.csv`, bridge, decode, classify, tables |
| `scripts/nn_decode_figures.py` | per-language figure and a contact sheet of decoded pictures only |
| `src/decode_eval.py` | pure scoring functions (job list, restricted label, outcome, chance, summary) |
| `tests/test_decode_eval.py` | tests for those functions |

## How to run

```bash
.venv/bin/python -m pip install -r requirements.txt      # diffusers, accelerate
.venv/bin/python -m scripts.run_core --models dinov3_h     # writes embeddings/core_dinov3_h.npz, about 3 min
.venv/bin/python -m scripts.nn_examples                    # writes core/nn_examples.csv (committed)
.venv/bin/python -m scripts.nn_decode --model dinov3_h     # the words in nn_examples.csv
.venv/bin/python -m scripts.nn_decode --model dinov3_h --scope wrong --langs en es fr ru   # every wrong word
```

First use downloads about 6.4 GB for the decoder (UNet 3.5 GB, image encoder 1.2 GB, text encoder
1.4 GB, VAE 0.3 GB) and a small classifier. On a slow connection the Hugging Face download can stall;
resuming the four `.safetensors` files with `curl -C -` works. On an Apple Silicon Mac (MPS) one picture
takes about 11 s. The default run is 57 words plus 50 ceiling pictures, about 20 minutes, plus a few
minutes the first time to embed the 4,750 bridge photos (cached in `embeddings/bridge_dinov3_h.npz`).
Pictures already on disk are reused; `--redraw` draws them again.

Outputs, all under `results/uffe0520/` (your own `results/<git user>/`):

| path | committed? |
|---|---|
| `core/nn_decode_dinov3_h[_wrong].csv`: one row per picture, label and outcome | yes |
| `core/nn_decode_dinov3_h[_wrong]_summary.csv`: shares, intervals, chance, bridge cosine | yes |
| `core/nn_decode_dinov3_h[_wrong].jpg`: decoded pictures only, no photos | yes |
| `core/generated/dinov3_h/nn_decode/`: single decoded pictures | no, gitignored |
| `core/nearest/decode/`: per-language figures, contain ImageNet photos | no, gitignored |

Figure row: word image | picture decoded from it | decoded mean photo of the word's concept | decoded
mean photo of the model's pick | the 6 nearest photos. Decode frame: green = classifier sees the word's
concept, red = the model's pick, orange = neither.

## Status

- Done: code, tests (`pytest -q tests` passes), symlink-safe ignore rules.
- Checked: the rank-1 picks recomputed from `core_dinov3_h.npz` agree with `nn_examples.csv` for all 57
  words. The example set has 20 right and 37 wrong words; only 3 to 6 wrong words per language.
- Not run yet: the decoder download was still in progress when this was written. **No decode numbers
  from this branch exist yet.** The only numbers are from the earlier pilot (8 hand-picked concepts,
  `results/ahmetsukrukilic/core/generated_dinov3_h_subset_summary.csv`): bridge held-out cosine 0.62,
  mean-photo decodes recognised 7 of 8 times among the 50, English word decodes 4 of 8.

## Open questions and next steps

1. Ceiling against word decodes per language: top-1 among the 50 with 95% intervals (summary rows
   `ceiling` and `all`).
2. For wrong words: is the decode classified as the true concept, the pick, or neither? With 3 to 6
   wrong words per language the intervals will be wide; `--scope wrong` decodes every wrong word for a
   firmer answer.
3. If decodes fail, decide where: photo decodes also poor means a bridge or decoder bottleneck; photo
   decodes fine but word decodes not means the word embeddings themselves carry little of the concept.
   Also check whether word decodes all look alike (column `label_diversity`).
4. Possible post-training if the bridge is the bottleneck: an MLP bridge first, then a DINO-conditioned
   adapter for the decoder on a cluster. Always trained on photos of untested classes only, never on
   word images or the 50 tested classes. **No post-training has been started, and none should be
   without the user's go-ahead.**
5. Optional: the same run for CLIP-B/16 (`--model clip_b16`, needs `core_clip_b16.npz` and its own
   bridge).

## Rules

- Never commit ImageNet photos or anything made from them (HANDOVER.md, "Things that are easy to get
  wrong"). Figures with photos go under `results/*/core/nearest/`, single pictures under
  `results/*/core/generated/`; both are gitignored. A sheet of only decoded pictures may be committed.
- Results only under your own `results/<git user>/` folder.
- Do not change `data/paper_class_names.tsv`, `data/photos/manifest.json`, or `N_CONCEPTS` and
  `SAMPLE_SEED` in `src/config.py`.
- Worktrees can share the large data through symlinks; `.gitignore` has rules that match symlinks too
  (a `dir/` pattern does not).
