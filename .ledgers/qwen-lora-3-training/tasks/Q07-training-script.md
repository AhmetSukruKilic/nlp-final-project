# Q07 — LoRA training script and Mac smoke run
REPO: this · Depends: Q06 · Status: in_progress
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

This task writes the training loop (ADR-QL01) with the two LoRA placements (ADR-QL04) and proves it on the
Mac with a tiny run. Q08 moves it to DTU HPC; Q09 runs it for real.

## Before / After

| | Today | After this task |
|---|---|---|
| Someone wants to fine-tune | No code | `python -m scripts.train_lora --target lm|vision --lr 1e-4 --seed 0 --out DIR` |
| `--target lm` | — | Only `model.language_model` LoRA weights train; vision and merger frozen |
| `--target vision` | — | Only ViT-block LoRA weights and the full merger train; LM frozen |
| Output | — | `DIR/adapter/` (PEFT format, plus `merger.safetensors` for vision), `DIR/train_log.csv` (step, loss, lr), `DIR/config.json` (every argument, git commit, dataset stats hash) |
| Dev metric | — | `--eval-dev` prints V+3-style accuracy on dev word images → English for es, ru, ar |

**Unchanged on purpose:** `src/vlm.py` (training builds inputs with `src.ft_dataset`, which mirrors its
template); base model files in the Hugging Face cache.

## Non-negotiables
- Target modules by full-path regex, never bare names (the LM and ViT share `gate_proj` etc.):
  LM `r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"`;
  vision `r"model\.visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate|up|down)_proj)"`; vision also sets
  `requires_grad` on every `model.visual.merger` parameter. A test asserts the trainable parameter
  names for each target on a tiny random config.
- LoRA r 16, alpha 32, dropout 0.05; AdamW; cosine with 3% warm-up; effective batch 16 via gradient
  accumulation; 2 epochs; gradient clipping 1.0. All from PLAN.md, all overridable by flags, defaults fixed.
- Seeds: `torch`, `numpy`, `random` and the data order all from `--seed`.
- dtype flag `--dtype {float32,float16,bfloat16}`; fp16 uses `torch.amp` GradScaler; Mac smoke uses float32.
- Checkpoint every N steps and resume with `--resume` (HPC jobs have wall-time limits).

## Context (anchors)
- `src/ft_dataset.py` (Q06) — `collate(processor, examples)`, jsonl readers.
- `src/vlm.py` — `VLM_ID` :26; `VLM.__init__` :74 (loading with `AutoModelForImageTextToText`), `reply` :163
  (greedy decode, reuse its logic for `--eval-dev`).
- `src/behaviour.py` — `is_correct`, `names_of` (scoring for the dev metric).
- `REFERENCE.md` "The model" — module paths and sizes.
- `requirements.txt` — no `peft` yet.

## Files touched
- `requirements.txt` — edit (`peft`)
- `src/ft_train.py` — create (`trainable_modules(model, target)`, `build_model(target, dtype)`,
  `train(args)`, `eval_dev(model, processor, examples)`, `save`/`load_adapter`)
- `scripts/train_lora.py` — create (CLI, docstring with the commands)
- `tests/test_ft_train.py` — create
- `.gitignore` — edit (`results/*/adapters/`, `runs/`)

## Steps
- [ ] Install `peft` (pin the installed version in `requirements.txt`).
- [ ] Write `src/ft_train.py` and `scripts/train_lora.py`.
- [ ] Tests on a tiny random `Qwen2_5_VLConfig` (2 ViT blocks, 2 LM layers, small widths; no download):
      (1) `lm` target: every trainable name matches the LM regex, none contains `visual`;
      (2) `vision` target: trainable names are ViT LoRA or merger, none contains `language_model`;
      (3) one optimizer step changes only trainable tensors (compare state dicts);
      (4) save → load reproduces the logits on a fixed input;
      (5) negative case — bare-name targeting (`["gate_proj"]`) would select both sides (documents why
      the regex is needed).
- [ ] Mac smoke, real model, float32: `--limit 32 --max-steps 8 --target lm` and the same for `vision`;
      loss finite and printed; adapter saved; reload + `--eval-dev --limit 12` runs.
- [ ] Record seconds per step on the Mac and peak memory in `## Notes` (input for Q08 job sizing).
- [ ] Run the `verify-experiment` skill.

## Definition of done
- Both targets train for 8 steps on the Mac without error and save adapters that reload to identical logits.
- Tests pin which parameters each target trains.

## Verification
```bash
.venv/bin/python -m pytest -q tests && d=$(mktemp -d) && .venv/bin/python -m scripts.train_lora --target lm --limit 32 --max-steps 8 --dtype float32 --seed 0 --out "$d/lm" && .venv/bin/python -m scripts.train_lora --target vision --limit 32 --max-steps 8 --dtype float32 --seed 0 --out "$d/vision" && ls "$d/lm/adapter" "$d/vision/adapter" && tail -3 "$d/lm/train_log.csv" "$d/vision/train_log.csv"
```

Expected: tests pass; both runs finish; adapter folders listed; last log lines show finite losses.

## Notes
