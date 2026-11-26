# Plans and ledgers

Written: 2026-11-25. Plans here are single files for work too small or too uncertain for a task ledger.
Ledgers are folders with `PLAN.md`, `DECISIONS.md`, `STATE.md` and numbered tasks.

## Plans (`.ledgers/plans/`)

- `intrinsic-eval.md` (planned, last priority): SPEC A1 WordSim-353 and A2 Google analogies on the vision word vectors; download sources checked; needs word-vectors E0 (W02–W05).
- `diffusion-full-run.md` (planned, deferred): the full 50-concept `scripts/generate.py` run; not worth doing now, run only if Uffe's `nn_decode.py` ceiling is good and the team wants section 6 over all 50 words.
- `ocr-text-in-photos.md` (proposal, needs team agreement): OCR on DINOv3-H's nearest photos to test whether it reads words because they are printed on things.
- `presentation-slides.md` (planned): 10-slide outline for the 8-minute talk on Friday 27 November 2026, one figure and one CSV number per slide, no ImageNet photos.

## Ledgers (`.ledgers/`)

- `crosslang-cosine/`: SPEC X, cross-language agreement; only the image-only parts are in scope (ADR-XL18).
- `word-vectors/`: SPEC E0 (MUSE vocabulary, embedding cache, fastText) plus B translation, D1 regression and A3 space comparison (tasks W01–W10).
- `zeroshot-layers/`: SPEC C (classify photos of 200 classes from a written label) and D2 (the Part I test at every transformer block).

The Qwen ledgers (`qwen-lora*`, `vlm-completion`) moved to `oldplans/` on 2026-11-26: Qwen2.5-VL was trained
with text, so it is out of scope for the question of how an image-only model reads words.
