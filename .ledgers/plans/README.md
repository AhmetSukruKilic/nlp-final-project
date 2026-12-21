# Plans and ledgers

Written: 2026-11-25. Plans here are single files for work too small or too uncertain for a task ledger.
Ledgers are folders with `PLAN.md`, `DECISIONS.md`, `STATE.md` and numbered tasks.

## Plans (`.ledgers/plans/`)

- `intrinsic-eval.md` (planned, last priority): SPEC A1 WordSim-353 and A2 Google analogies on the vision word vectors; download sources checked; needs word-vectors E0 (W02–W05).
- `diffusion-full-run.md` (planned, deferred): the full 50-concept `scripts/generate.py` run; not worth doing now, run only if Uffe's `nn_decode.py` ceiling is good and the team wants section 6 over all 50 words.
- `ocr-text-in-photos.md` (proposal, needs team agreement): OCR on DINOv3-H's nearest photos to test whether it reads words because they are printed on things.
- `presentation-slides.md` (planned): 10-slide outline for the 8-minute talk on Friday 27 November 2026, one figure and one CSV number per slide, no ImageNet photos.

## Ledgers (`.ledgers/`)

- `qwen-lora/`: umbrella for the LoRA fine-tune of Qwen2.5-VL-3B on Spanish, Russian and Arabic (plan, decisions, reference, index of Q01–Q16). Tasks live in four ordered ledgers:
  - `qwen-lora-1-gate/` (Q01, Q02, Q15): SPEC Part F, seven-language baselines, stage-by-stage cosine gate that decides whether and how to train.
  - `qwen-lora-2-data/` (Q03–Q06): class split, LLM client, training names, dataset.
  - `qwen-lora-3-training/` (Q07–Q09): training script, DTU HPC, gated runs.
  - `qwen-lora-4-eval/` (Q10–Q14, Q16): adapter evaluation, outside benchmarks, write-up.
- `vlm-completion/`: the rest of Part V: route agreement on 500 words, V+2 activation patching, the polysemy mini-test.
- `word-vectors/`: SPEC E0 (MUSE vocabulary, embedding cache, fastText) plus B translation, D1 regression and A3 space comparison (tasks W01–W10).
- `text-rate/` (2026-12-21): causal test of the text-in-photos explanation. ResNet-18 from random weights on 10 classes with English class words pasted into 0/5/20/50% of training photos; English and Russian word images scored with the Part I centered-cosine rank-1. Untrained baseline first; ViT-Small and SimCLR follow-ups gated (T01–T08). Training on Colab.
- `zeroshot-layers/`: SPEC C (classify photos of 200 classes from a written label) and D2 (the Part I test at every transformer block).
