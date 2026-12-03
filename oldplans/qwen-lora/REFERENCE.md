# Qwen LoRA fine-tune — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-11-25
(`main` at `fb6a753`: Part V, V+1, V+3, V+4, Uffe's nearest-photo figures and diffusion decode). If reality
diverges, trust the code and fix this file.

## What the project is

A course project (HKU NLP, report due last day of revision week). Part I: do image-only models put a
rendered word and photos of the thing close together, in 7 languages? Part V: inside one VLM
(Qwen2.5-VL-3B), at which layer does the image of a word meet the typed word and the photo? Read
`FINDINGS.md` sections 7 to 10 for the Part V numbers this initiative starts from, and `SPEC.md` Part V
and V+ for the method.

## Machines

| Where | What runs there | Notes |
|---|---|---|
| Owner's Mac (Apple Silicon, MPS) | tests, Q02 baselines, Q04/Q05 LLM calls, Q07 tiny smoke | Qwen in float32 uses about 15 GB; `src.embed.pick_device` picks `mps` |
| DTU HPC (LSF) | Q08 setup, Q09 training, Q12/Q13 evaluation | `bsub < job.lsf`; queues to verify with `bqueues` (likely `gpuv100`, `gpua100`); V100 has no bf16 |
| Course LLM gateway | Q05 translations | `https://st4011.loping151.net/v1`, OpenAI-compatible, key `NLP_LLM_API_KEY` (each user sets their own in `.env`); client source to port in `.ledgers/qwen-lora-2-data/reference/satir-llm/` |

The saved Part V hidden states exist only on the owner's Mac:
`results/ahmetsukrukilic/embeddings/vlm_qwen25_vl_3b.npz` (273 MB) and `vlm_conflict_qwen25_vl_3b.npz`
(152 MB). On a new machine run `run_vlm` then `run_conflict` before `run_behaviour`.

## Commands

```bash
bash scripts/setup.sh                                  # venv, fonts, ImageNet val parquet (700 MB), photos, tests
.venv/bin/python -m pytest -q tests                    # unit tests (44 at ledger start); never run pytest on legacy/
.venv/bin/python -m scripts.run_vlm --smoke            # Qwen loads, 37 states (embedding + 36 layers)
.venv/bin/python -m scripts.run_vlm                    # Part V full run
.venv/bin/python -m scripts.run_conflict               # V+1 (needs run_vlm states)
.venv/bin/python -m scripts.run_behaviour              # V+3 (needs run_vlm and run_conflict states)
.venv/bin/python -m scripts.build_site                 # rebuild site/index.html from results
```

Results go to `results/<user>/` where `<user>` = `src.config.results_user()` (git user.name, lower-cased;
the owner's is `ahmetsukrukilic`). Never hard-code that name in code; use `CORE_DIR`, `EMBEDDINGS_DIR`.

## The model (Qwen/Qwen2.5-VL-3B-Instruct, transformers 5.23)

```
image 224x224 → ViT model.visual (32 blocks, width 1280, patch 14 → 16x16 = 256 patches)
             → merger model.visual.merger: RMSNorm, group 2x2 patches → 5120, Linear 5120→5120, GELU, Linear 5120→2048
             → 64 image tokens of width 2048
             → LM model.language_model (36 decoder layers, width 2048) with the text tokens → lm_head
```

Module names for LoRA (from `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`):
- LM decoder layers: `self_attn.{q_proj,k_proj,v_proj,o_proj}`, `mlp.{gate_proj,up_proj,down_proj}`.
- ViT blocks (`Qwen2_5_VLVisionAttention` :254): `attn.qkv`, `attn.proj`; vision MLP (`Qwen2_5_VLMLP` :79):
  `mlp.{gate_proj,up_proj,down_proj}`. The same names occur in the LM, so target by full module path
  (regex on `visual.blocks` vs `language_model.layers`), never by bare name.
- Merger: `Qwen2_5_VLPatchMerger` :180, `ln_q` and `mlp.0`, `mlp.2`.
- `peft` is not installed at ledger start; Q07 adds it.

Template (from `results/<user>/core/vlm_meta.json`):
`<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{slot}<|im_end|>\n<|im_start|>assistant\n`
with 64 image tokens per 224x224 image. Part V uses slot `"."` (FILLER) and reads the last token.

## Key code anchors

- `src/vlm.py`
  - `VLM_KEY = "qwen25_vl_3b"`, `VLM_ID` :25-26, `FILLER = "."` :27.
  - `VLM.__init__` :74 — loads processor and model in float32, registers hooks on
    `self.model.model.language_model.layers` (input of layer 0 + output of every layer = 37 states).
  - `VLM.prompt(slot)` :98 — the chat template with one image. Training must build inputs through this.
  - `VLM._inputs(images, slots)` :102 — PIL conversion + processor call.
  - `VLM.states` :109, `VLM.reply` :163 (greedy, 12 new tokens).
- `scripts/run_vlm.py` — `LANGS = ("en", "es", "ru", "zh")` :32, `PAIRS` :34, `main` writes
  `vlm_layers.csv`, `vlm_logit_lens.csv`, `vlm_layers.png`, `vlm_logit_lens.png`, `vlm_meta.json`, and
  `EMBEDDINGS_DIR / f"vlm_{VLM_KEY}.npz"`.
- `scripts/run_behaviour.py` — `LANGS` :31, `ASK` :34 (the four questions; `("pixels", "english")` is the
  training question of ADR-QL03), loads both npz files :75 and :79, writes `vlm_behaviour.csv`,
  `vlm_behaviour_summary.csv`, `vlm_behaviour.png`.
- `scripts/run_conflict.py` — `LANGS = ("en", "zh")` :34; example sheet goes to `CORE_DIR / "nearest"`
  (gitignored, contains ImageNet photos).
- `src/behaviour.py` — `names_of` :17 (all accepted names of a concept), `is_correct` :27, `summarize` :42.
- `src/render.py` — `render_word(text, font_path, font_size)` :13, `render_words(words, lang)` :32.
- `scripts/run_rendering.py` — V+4 font styles `FONTS` :36 (`sans`, `serif`, `bold`, `hand`; Latin/Cyrillic
  and Mandarin only, no Arabic), `SIZE_RULES = ("lang", "fixed")` :42, `size_of` :46.
- `src/config.py` — `CLASS_NAMES_PATH`, `N_CONCEPTS = 50`, `SAMPLE_SEED = 0`, `IMAGENET_REPO`,
  `IMAGENET_VAL_FILES`, `DOWNLOAD_DIR`, `IMG_SIZE = 224`, `TRANSLATIONS_PATH`, `LANG_NAMES`, `FONTS`,
  `FONT_SIZE`, `N_BOOT = 1000`, `SEED = 0`.
- `src/concepts.py` — `load_class_names` :13 (200 rows), `sample_concepts` :20 (the 50 test concepts),
  `load_translations(lang)` :29 (test concepts only; columns es fr ru ar ja zh).
- `scripts/fetch_photos.py` — how to read the val parquet: `hf_hub_download(IMAGENET_REPO, f,
  repo_type="dataset", local_dir=DOWNLOAD_DIR / "imagenet_val")`; class names from the parquet schema
  metadata (`json.loads(file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]`),
  labels from column `label`; 50 val photos per class, 256x256, center-cropped to 224 like `fetch_photos`.
- `src/compare.py` — `bootstrap_ci`, `correct_ranks`, `similarity`; reuse for intervals.
- `scripts/build_site.py` + `site/template.html` — results page; each part adds one section.
- Not part of this initiative, do not edit: `scripts/generate.py` (diffusion pilot), `scripts/nn_decode.py`,
  `scripts/nn_decode_figures.py`, `src/decode_eval.py` (Uffe's diffusion decode, `docs/diffusion-decode.md`),
  `scripts/nn_examples.py`, `src/neighbours.py` (Uffe's nearest-photo figures).

## Data facts

- `data/paper_class_names.tsv`: 200 rows, `word, wnid, imagenet_index, category, class_name`
  (`class_name` = the full ImageNet synonym string, e.g. `accordion, piano accordion, squeeze box`).
- `data/translations.tsv`: the 50 test words in es, fr, ru, ar, ja, zh (hand translated, unreviewed).
- `data/photos/manifest.json`: the 50 concepts' 20 photos each; photos themselves gitignored.
- MUSE dictionaries: `https://dl.fbaipublicfiles.com/arrival/dictionaries/{src}-{tgt}.txt` (full) and
  `.0-5000.txt` / `.5000-6500.txt` splits; one `source target` pair per line. `en-es`, `en-ru`, `en-ar`
  are expected to exist; Q05 verifies before relying on them.

## Code and data files this initiative creates

`src/llm/` (Q04), `config/llm.yaml` (Q04), `src/ft_split.py` + `scripts/build_ft_split.py` (Q03),
`src/ft_names.py` + `scripts/build_ft_names.py` (Q05), `src/ft_dataset.py` + `scripts/build_ft_dataset.py`
(Q06), `src/ft_train.py` + `scripts/train_lora.py` (Q07), `hpc/` (Q08), `src/ft_compare.py` +
`scripts/ft_compare.py` (Q12), `scripts/run_ft_benchmarks.py` (Q13), `data/finetune/` (Q03, Q05, Q06).

## Conventions

- **Fixed before seen.** Every method detail goes into `SPEC.md` before the run that produces its numbers
  (see how V+1 to V+4 are written). A change after seeing results is a new ADR, never a silent edit.
- **Tests on synthetic data** with a known answer, one test file per `src/` module (`tests/test_vlm.py`,
  `tests/test_compare.py` show the style). Tests must not download models; build tiny configs instead.
- **Data hygiene**: no `.venv`, `*.npz`, weights, adapters, `.env` or caches committed; results only under
  your own `results/<user>/`. Changed 2026-11-25 by the owner (PR #6, #7): ImageNet contact sheets in
  `results/*/core/nearest/` and single generated images in `results/*/core/generated/` are now committed,
  and the `verify-data-hygiene` skill was removed. Training data (`data/finetune/*.jsonl`) still references
  parquet rows instead of copying photos.
- **Experiments** (`.claude/skills/verify-experiment/SKILL.md`) and **write-ups**
  (`.claude/skills/verify-findings/SKILL.md`): run the matching skill before calling a task done.
- **Shared inputs** need team agreement: `data/paper_class_names.tsv`, `data/photos/manifest.json`,
  `N_CONCEPTS`/`SAMPLE_SEED`.
- **Git**: feature branch per task or per cluster; merge into `main` only through a PR (README "Team
  rules"). Commit message `Q{NN}: <title>`. No AI attribution lines in commits or PRs (owner rule).
- **Ledgers live in `.ledgers/<slug>/`** in this repo, not at the repo root as the copied
  `plan-initiative` skill's default says. This initiative is split (ADR-QL15): umbrella `.ledgers/qwen-lora/`
  (PLAN, DECISIONS, REFERENCE, index STATE) and task ledgers `qwen-lora-1-gate`, `-2-data`, `-3-training`,
  `-4-eval`.
- **Secrets**: never print, copy or commit the LLM key. Read it only through `src/llm` (`NLP_LLM_API_KEY`).
- Style: plain short sentences in docs; tables for numbers; no marketing words (see `FINDINGS.md`).
