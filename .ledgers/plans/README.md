# Plans and ledgers

Written: 2026-11-25. Plans here are single files for work too small or too uncertain for a task ledger.
Ledgers are folders with `PLAN.md`, `DECISIONS.md`, `STATE.md` and numbered tasks.

## Plans (`.ledgers/plans/`)

- `intrinsic-eval.md` (planned, last priority): SPEC A1 WordSim-353 and A2 Google analogies on the vision word vectors; download sources checked; needs word-vectors E0 (W02–W05).
- `diffusion-full-run.md` (planned, deferred): the full 50-concept `scripts/generate.py` run; not worth doing now, run only if Uffe's `nn_decode.py` ceiling is good and the team wants section 6 over all 50 words.
- `ocr-text-in-photos.md` (proposal, needs team agreement): OCR on DINOv3-H's nearest photos to test whether it reads words because they are printed on things.
- `presentation-slides.md` (planned): 10-slide outline for the 8-minute talk on Friday 27 November 2026, one figure and one CSV number per slide, no ImageNet photos.

## Ledgers (`.ledgers/`)

- `qwen-lora/`: LoRA fine-tune of Qwen2.5-VL-3B on Spanish, Russian and Arabic so written words land on their meaning, scored with the project's own tests (tasks Q01–Q14).
- `vlm-completion/`: the rest of Part V: route agreement on 500 words, V+2 activation patching, the polysemy mini-test.
- `word-vectors/`: SPEC E0 (MUSE vocabulary, embedding cache, fastText) plus B translation, D1 regression and A3 space comparison (tasks W01–W10).
- `zeroshot-layers/`: SPEC C (classify photos of 200 classes from a written label) and D2 (the Part I test at every transformer block).
