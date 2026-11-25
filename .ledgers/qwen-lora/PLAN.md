# Qwen LoRA fine-tune — PLAN (Architecture)

Written once. Amend only via a new `DECISIONS.md` ADR-QL entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

Part V showed that Qwen2.5-VL-3B reads Spanish and Russian word images almost perfectly (V+3 "read"
0.96 to 1.00) but links them to the thing far less well than English or Mandarin (word image → photos,
best layer: English 0.90, Mandarin 0.84, Russian 0.50, Spanish 0.48). This initiative fine-tunes the
model with LoRA on Spanish, Russian and Arabic so that a written word in those languages lands on its
meaning, then shows with the project's own tests and one outside benchmark whether it worked, whether it
transfers to languages never trained (French, Japanese), whether English and Mandarin are kept, and
which part of the model (language model or vision encoder) carries the gain.

## The invariant this initiative must not weaken

> Our 50 test concepts and the held-out languages (French, Japanese) never appear in training data, and
> base and fine-tuned models are scored by the same unchanged evaluation scripts.

Training classes come only from ImageNet classes outside all 200 paper names, minus any class whose
English name shares a word with a test name, and minus any training name that equals a test translation
in the same language (ADR-QL05). Evaluation code changes only by an `--adapter`/`--tag` option that loads
weights and renames outputs; templates, read-outs, scoring and the 50-concept sample stay byte-for-byte
the same (ADR-QL08). Part I code (`scripts/run_core.py`, the three Part I models) is not touched.

## Topology

```
 Mac (Apple Silicon, float32)                     DTU HPC (LSF, bsub, CUDA)
 ───────────────────────────                      ─────────────────────────
 Q02 base baselines, 7 languages                  Q08 setup: venv, data, smoke job
 Q04 src/llm ──HTTPS──► course gateway            Q09 LoRA runs: lr sweep, 2 targets x 3 seeds
          (st4011.loping151.net/v1,                   └─► adapters (gitignored) + ft_runs.csv
           key NLP_LLM_API_KEY in .env)           Q12/Q13 eval of base + 6 adapters
 Q05 names.tsv  ◄── MUSE dictionaries                  (same scripts as the Mac, --adapter/--tag)
 Q06 examples (rows point into the ImageNet val parquet, no pixels committed)
 Q07 training script, tiny smoke run

 Qwen2.5-VL-3B-Instruct
   image 224x224 ─► ViT (32 blocks, 1280) ─► merger MLP 5120→5120→2048 ─► LM (36 layers, 2048) ─► reply
                     └ run B: LoRA here       └ run B: fully trained        └ run A: LoRA here
```

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| ADR-QL01 | Model and training code | Qwen2.5-VL-3B-Instruct; own loop with transformers + PEFT reusing `src/vlm.py`'s template | Same model and inputs as Part V; full control of LoRA placement |
| ADR-QL02 | Languages | Train es, ru, ar; hold out fr, ja; en, zh only as forgetting checks | Held-out languages test transfer, not memorisation |
| ADR-QL03 | Training task | Both directions: word image in X → English name; photo → name in X | Teaches meaning, not reading (reading is already at ceiling) |
| ADR-QL04 | Where LoRA goes | Run A: LM only. Run B: ViT LoRA + merger fully trained. 3 seeds each | Locates the gap; ties to Part V layer curves |
| ADR-QL05 | Train/test split | ImageNet classes outside all 200 paper names, minus word overlap with test names; 50 of them held out as dev classes | No test leakage |
| ADR-QL06 | Training data | ImageNet val parquet (50 photos per class, already downloaded); names from MUSE, gateway LLM for gaps; 30-per-language native spot check | Photos on disk; names traceable by source |
| ADR-QL07 | Compute | DTU HPC, LSF; fp16 on V100, bf16 on A100; job files in `hpc/` | The cluster the owner has |
| ADR-QL08 | Evaluation | Part V, V+3, V+1 scripts unchanged except `--adapter`/`--tag`; Part V and V+3 on 7 languages | Same scorer for base and fine-tuned |
| ADR-QL09 | Outside benchmarks | One multilingual + one English benchmark, picked by research task Q11 | Gain must show beyond our 50 words |
| ADR-QL10 | Done | Base vs fine-tuned tables, 7 languages, 95% intervals, FINDINGS + results-page sections; honest null counts | Report-ready |
| ADR-QL11 | SPEC | New SPEC Part F; "Out of scope" training lines amended | SPEC currently forbids training |
| ADR-QL12 | LLM client | Port SatIR's client (`src/satir/llm/`) into `src/llm/` with tests and `config/llm.yaml`; key `NLP_LLM_API_KEY`; cap 50 HKD | Already built and tested; cache means no paid call twice |
| ADR-QL13 | Where is a language's signal lost? | Stage diagnostic S0 patch → S1 ViT → S2 merger → S3 LM layers → S4 reply, base (Q15) and adapters (Q16) | Tells run A from run B before and after training |
| ADR-QL14 | Check embeddings before training? | Q15 is a gate for Q09: per-language verdict (train-A, train-B, rethink, drop, none) from rank-1 and cosine per stage | Days of HPC work only where the cheap check says it can help |
| ADR-QL15 | One ledger or several? | Umbrella + four ordered ledgers (1 gate, 2 data, 3 training, 4 eval), IDs unchanged | The single ledger was too stacked |
| ADR-QL16 | Who extracts the stage embeddings? | Kenji's crosslang-cosine C11 (`src/qwen_states.py`); Q15 and Q16 import it and wait for it | Owner's call; one code path for base and adapters |
| ADR-QL17 | Who holds the gateway key and HPC account? | Uffe, his own; SatIR client copied into `qwen-lora-2-data/reference/satir-llm/` | Owner is no longer a blocker |

## Data contract

Committed (small, text):
- `data/finetune/split.tsv` — one row per ImageNet class used: `imagenet_index, wnid, class_name, english,
  role` (`train` or `dev`). Built by Q03, deterministic from `SEED`.
- `data/finetune/names.tsv` — `imagenet_index, english, es, ru, ar, source_es, source_ru, source_ar`
  (`muse` or `llm`). Built by Q05.
- `data/finetune/spot_check.tsv` — 30 random rows per language for native review, with a `verdict` column.
- `data/finetune/dataset_stats.json` — counts per split, language, direction. Built by Q06.
- `results/<user>/core/ft_*.csv|png` — sweep, runs, comparisons, benchmarks.

Not committed (gitignored): `data/finetune/examples_*.jsonl` (regenerable, Q06), `results/*/adapters/`
(LoRA weights), `.env`, `cache/` (LLM response cache), everything under `.downloads/`.

## Training contract

- Example = one chat turn through `VLM.prompt`'s template: one 224x224 image, one question, one answer.
  Loss only on the answer tokens (+ end-of-turn token).
- Word image → English: image from `src/render.py` (fonts `sans`, `serif`, `bold`, `hand` of V+4, size
  rules `lang` and `fixed`: 8 images per class per language); question is V+3's
  `ASK["pixels", "english"]` verbatim; answer is the class's `english` name.
- Photo → name in X: 8 photos per class drawn with `SEED`; question
  `"What is this called in {Language}? Answer with the name only."`; answer is the X name.
- Per train class: 3 languages x (8 + 8) = 48 examples. Dev classes: same construction, used only for the
  learning-rate sweep metric (V+3-style reply accuracy on word image → English, es/ru/ar).
- LoRA defaults (fixed in SPEC Part F by Q01): rank 16, alpha 32, dropout 0.05; run A targets
  `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` inside `model.language_model`; run B
  targets `qkv, proj, gate_proj, up_proj, down_proj` inside `model.visual.blocks` and trains
  `model.visual.merger` fully. AdamW, cosine schedule, 3% warm-up, effective batch 16, 2 epochs.
  Learning-rate sweep {5e-5, 1e-4, 2e-4} per target on seed 0; best by dev metric; then seeds 0, 1, 2.

## Phasing (ADR-QL15: one ledger per phase)

1. `.ledgers/qwen-lora-1-gate/` (Q01, Q02, Q15) — SPEC, 7-language baselines, stage diagnostic and the
   cosine gate. Runs first; its verdict decides which training runs happen.
2. `.ledgers/qwen-lora-2-data/` (Q03, Q04, Q05, Q06) — split, LLM client, names, dataset. Runs in parallel
   with 1; not gated.
3. `.ledgers/qwen-lora-3-training/` (Q07, Q08, Q09) — script and HPC need 2; Q09 also needs 1's gate.
4. `.ledgers/qwen-lora-4-eval/` (Q10, Q11, Q12, Q13, Q16, Q14) — adapter option and benchmark choice early;
   the rest after 3.

Umbrella index with all cross-ledger blockers: `.ledgers/qwen-lora/STATE.md`.

## Out of scope (post-initiative)

- Qwen2.5-VL-7B or any other VLM.
- Full fine-tuning (all weights). Only LoRA, plus the merger in run B.
- Training on French, Japanese, Mandarin or English.
- ImageNet's 1.28M-image training split.
- Changing the Part V template, read-outs, the 50-concept sample, or Part I.
- A third LoRA run on late LM layers only (28–36): Backlog.
- Fine-tuning the Part I image-only models (DINOv3-H, CLIP).
