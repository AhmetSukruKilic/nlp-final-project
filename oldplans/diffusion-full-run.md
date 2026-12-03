# Diffusion decode: the full 50-concept run of `scripts/generate.py`

Status: **planned, deferred.** Not for the presentation. Run only if the condition in "Decision" holds.
Written: 2026-11-25, from `main` at e30ecd4.

## Goal

HANDOVER.md open item: "Full 50-concept run of `scripts/generate.py` (about 45 minutes) if the pictures
are wanted beyond the pilot." The pilot (FINDINGS section 6) decoded 8 hand-picked concepts. The full run
decodes all 50 concepts, from the mean photo embedding and from the word image in English, Spanish,
Russian and Mandarin, and scores every picture with ConvNeXt-Tiny. It would replace the hand-picked
8-concept table with a number over all 50.

## Why not a ledger

One existing script, one command, no new code.

## How it relates to `scripts/nn_decode.py` (Uffe, `docs/diffusion-decode.md`)

Both use the same pieces: `nn_decode.py` imports `bridge_data`, `fit_bridge`, `to_decoder_space`, `draw`,
`load_decoder` and `classify` from `generate.py`. Same bridge (ridge, 4,750 photos of the 950 untested
classes, `embeddings/bridge_dinov3_h.npz`), same decoder, same seed, same 20 steps.

| | `generate.py` full run | `nn_decode.py` (default `--scope examples`) | `nn_decode.py --scope wrong` |
|---|---|---|---|
| words | all 50 concepts × en, es, ru, zh | 57 chosen words (20 right, 37 wrong) from `nn_examples.csv` | every word DINOv3-H gets wrong, chosen languages |
| photo decodes (ceiling) | all 50 | all 50 | all 50 |
| score | right class top-1 / top-5 of 1,000, top-1 of 50 | label among 50 sorted into true / pick / neither, bootstrap intervals, two chance levels | same |
| answers | "how often does a word decode to its own concept?" over all words, unbiased | "for a wrong word, does the picture show the true concept or the model's pick?" | same, more words |
| time (MPS, ~11 s per picture) | 250 pictures, about 46 min | 107 pictures, about 20 min | depends on the number of wrong words |
| state | not run | code and tests merged; **no decode numbers exist yet** (doc, Status) | not run |

`nn_decode.py`'s 50 ceiling pictures are the same decodes as the `photo` column of the full run. What the
full run adds is the right-word decodes over all 50 words in each language, with the pilot's 1,000-class
scoring. `nn_decode.py` covers the wrong words better and adds the true/pick/neither question.

## Decision

**Not worth doing now.** Reasons:

1. SPEC "Out of scope" says "The diffusion pictures stay an 8-concept illustration." The full run would
   go against the written plan unless the team changes it.
2. It is not on the presentation path (SPEC priority table) and the course-overlap note in SPEC Part II
   puts the diffusion decoder in the vision half (ELEC4542), not the NLP half.
3. `nn_decode.py` answers the sharper question and produces the ceiling for all 50 concepts. If that
   ceiling is poor, the full run is pointless: any word decode failure would be the bridge's fault.

**Run it later only if** both hold: (a) the team wants FINDINGS section 6 in the report with a number
over all 50 words instead of 8 hand-picked ones, and (b) Uffe's `nn_decode.py` ceiling (summary row
`ceiling`) recognises at least half of the 50 mean-photo decodes among the 50 (the pilot had 7 of 8).
Proposed threshold; confirm with the team.

`docs/diffusion-decode.md` (Open questions, item 4): no post-training (MLP bridge, DINO-conditioned
adapter) has been started, and none should be without the owner's go-ahead. The full run is inference
only and trains nothing except the same ridge bridge, so it does not need that go-ahead; it must not
grow into a bridge-training step.

## Steps

- [ ] 1. Wait for Uffe's `nn_decode.py` run and read `results/uffe0520/core/nn_decode_dinov3_h_summary.csv`,
      row `ceiling`. Record the share here. If below the threshold, close this plan as "not run, bridge
      is the bottleneck".
- [ ] 2. Team confirms (a) above, and SPEC "Out of scope" is amended to allow the 50-concept run.
- [ ] 3. Check the preconditions (commands below): decoder in the Hugging Face cache, bridge cache, core
      embeddings.
- [ ] 4. Run the full command on a plugged-in Mac, about 46 minutes.
- [ ] 5. Check outputs and data hygiene (Verification).
- [ ] 6. Update FINDINGS section 6 with the 50-concept table beside the 8-concept pilot; keep both.
      `scripts/build_site.py` reads only `generated_dinov3_h_subset.csv`; point it at the full CSV only
      if the team wants the site changed.
- [ ] 7. Tick the HANDOVER open item, or rewrite it as "superseded by `nn_decode.py`" if step 1 ends the plan.

## Commands

```bash
# preconditions (read-only)
ls results/ahmetsukrukilic/embeddings/core_dinov3_h.npz results/ahmetsukrukilic/embeddings/bridge_dinov3_h.npz
du -shL ~/.cache/huggingface/hub/models--sd2-community--stable-diffusion-2-1-unclip-small   # 12 GB on 2026-11-25: complete
# the run: no --words, so all 50 concepts; default --langs en es ru zh, --steps 20, --size 512
.venv/bin/python -m scripts.generate --model dinov3_h
```

On 2026-11-25 all three preconditions were met on the owner's Mac (core and bridge caches exist; the
decoder's four `.safetensors` files are complete), so the run needs no download.

## Outputs

| path | committed? |
|---|---|
| `results/ahmetsukrukilic/core/generated_dinov3_h.csv` (250 rows: condition × word) | yes |
| `results/ahmetsukrukilic/core/generated_dinov3_h_summary.csv` | yes |
| `results/ahmetsukrukilic/core/generated_dinov3_h.jpg` (contact sheet, 50 rows × 5 columns of decoded pictures) | yes, decoded pictures only |
| `results/ahmetsukrukilic/core/generated/dinov3_h/{photo,en,es,ru,zh}/<word>.jpg` | yes since 2026-11-25 (owner's PR #6 un-ignored `results/*/core/generated/`) |

The full run has no `_subset` suffix, so the pilot files stay untouched. It does overwrite the single
pictures of the 8 pilot concepts in `generated/dinov3_h/`; same seed and settings, so they should be
identical.

## Data hygiene

- Single pictures stay under `results/*/core/generated/` (committed since PR #6). Never move them next to the CSVs.
- The contact sheet holds decoded pictures only, no ImageNet photo. Its `photos` column is decoded from
  photo embeddings, not a photo; `docs/diffusion-decode.md` allows committing such a sheet. Do not add
  real photos to it.
- Results only under `results/ahmetsukrukilic/`. Do not touch `results/uffe0520/`.
- Before any commit, check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged). The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7).

## Verification

```bash
git check-ignore -v results/ahmetsukrukilic/core/generated/dinov3_h/en/ant.jpg   # must print the rule
git status --porcelain results/   # only the three generated_dinov3_h.* files, no .jpg under generated/
.venv/bin/python -c "import pandas as pd; from src.config import CORE_DIR; s=pd.read_csv(CORE_DIR/'generated_dinov3_h_summary.csv'); print(s.to_string()); assert (s.n==50).all()"
```

Check by eye: the summary has five rows (photo, en, es, ru, zh) with `n = 50`; `bridge_heldout_cosine`
equals the pilot's 0.6163 (same bridge cache); the `photo` row's `top1_50` is in the same range as the
`nn_decode.py` ceiling; the decoded pictures for the 8 pilot concepts match the pilot sheet.

## Risks

- The decoder fills in plausible detail; a recognised picture is weak evidence on its own (FINDINGS
  section 6). Report it as an illustration with chance levels (0.5% top-5 of 1,000, 2% best of 50).
- One seed per picture. Different seeds may change individual pictures.
- 46 minutes of MPS time; the Mac must not sleep. Pictures are not reused by `generate.py` (unlike
  `nn_decode.py`), so an interrupted run starts again.
- Scope creep into bridge training. That needs the owner's go-ahead (see Decision).

## Dependencies on ledgers

- None of `.ledgers/qwen-lora/`, `.ledgers/word-vectors/`, `.ledgers/vlm-completion/`,
  `.ledgers/zeroshot-layers/` need this, and it needs none of them. It uses only Part I caches.
- It depends on Uffe's `nn_decode.py` run (not a ledger task) for the go/no-go in step 1.
