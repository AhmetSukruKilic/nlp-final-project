# Part V completion — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-11-25
(`main` at `e30ecd4`, 51 tests pass). If reality diverges, trust the code and fix this file.

## What the project is

A course project (HKU NLP, report due last day of revision week). Part I: do image-only models put a
rendered word and photos of the thing close together, in 7 languages? Part V: inside one VLM
(Qwen2.5-VL-3B), at which layer does the image of a word meet the typed word and the photo? Read
`FINDINGS.md` sections 7 to 10 for the Part V numbers, and `SPEC.md` Part V (:261), "Polysemy mini-test"
(:309) and V+ (:316) for the method this ledger completes.

## Machines

| Where | What runs there | Notes |
|---|---|---|
| Owner's Mac (Apple Silicon, MPS) | everything in this ledger | Qwen in float32 uses about 15 GB; `src.embed.pick_device` picks `mps` |

Saved caches exist only on the owner's Mac (gitignored): `results/ahmetsukrukilic/embeddings/`
`vlm_qwen25_vl_3b.npz` (Part V, 50 concepts), `vlm_conflict_qwen25_vl_3b.npz` (V+1),
`core_dinov3_h.npz`, `core_clip_b16.npz` (Part I). On a new machine: `run_core`, `run_vlm`,
`run_conflict` first.

## Commands

```bash
bash scripts/setup.sh                                  # venv, fonts, ImageNet val parquet (700 MB), photos, tests
.venv/bin/python -m pytest -q tests                    # unit tests: 51 pass at ledger start; never run pytest on legacy/
.venv/bin/python -m scripts.run_vlm --smoke            # Qwen loads, 37 states
.venv/bin/python -m scripts.build_site                 # rebuild site/index.html from results
# created by this ledger:
.venv/bin/python -m scripts.run_agreement [--smoke] [--from-cache]   # V04
.venv/bin/python -m scripts.run_patching [--smoke]                   # V06
.venv/bin/python -m scripts.run_polysemy [--smoke]                   # V07
```

Results go to `results/<user>/` where `<user>` = `src.config.results_user()` (git user.name, lower-cased;
the owner's is `ahmetsukrukilic`). Never hard-code that name; use `CORE_DIR`, `EMBEDDINGS_DIR`.

## The model (Qwen/Qwen2.5-VL-3B-Instruct, transformers 5.23)

image 224x224 → ViT → merger → 64 image tokens (width 2048) → LM `model.model.language_model`, 36 decoder
layers → final norm → `lm_head` (151,936 tokens). Template (`results/<user>/core/vlm_meta.json`):
`<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{slot}<|im_end|>\n<|im_start|>assistant\n`.
Part V uses slot `"."` and reads the last token.

## Key code anchors

- `src/vlm.py`
  - `VLM_KEY = "qwen25_vl_3b"` :25, `VLM_ID` :26, `FILLER = "."` :27, `ROUTES` :28, `READOUTS = ("last", "mean")` :29,
    `N_PERM_LAYER = 1000` :30.
  - `blank_images(n)` :33; `token_ranks` :37; `layer_rows(Q, C, ...)` :49 — per-layer retrieval; returns NaN
    rows when a set is constant (:60), copy that rule.
  - `VLM.__init__` :74 — float32, `self._lm = self.model.model.language_model` :85, capture hooks: pre-hook on
    `layers[0]` (:87, input of block 0 = layer 0) and forward hook on every block (:88-89); `n_layers` = 37 :90.
    The hooks append to `self._captured` on every forward; clear it after any forward you run yourself.
  - `_keep_output` :95 — a block's output may be a tensor or a tuple (`output[0]`); a patch hook must handle both.
  - `prompt(slot)` :98, `_inputs(images, slots)` :102 (PIL + processor, `padding=True`).
  - `states(images, slots, batch_size=16)` :109 → `{"last": (N, 37, 2048), "mean": ...}`; batches only equal-length
    prompts and raises on padding (:129).
  - `lens(vectors)` :148; `first_token_ids(word)` :156 (with/without leading space, lower/capitalized);
    `reply` :163.
- `scripts/run_vlm.py` — `LANGS` :32, `PAIRS` :34, `extract` :51, `layers_table` :84, `plot_layers` :95 (figure
  style to copy), `main` :144, `--layers-only` :153 rewrites `vlm_layers.csv`. **Import only, do not edit.**
- `scripts/run_behaviour.py` — `ASK` :34-39 (the V+3 questions; V06 imports it), `LAYER = -1` :40, `hits` :43.
  **Import only.**
- `scripts/run_conflict.py` — `written = derangement(n, SEED)` :117, `pick = np.random.default_rng(SEED).integers(0,
  [len(p) for p in photos])` :118 (one photo per concept). **Import only.**
- `scripts/run_core.py` — `load_photos(manifest)` :42 (one (20,224,224,3) array per concept), `tile` :54; Part I
  cache `core_<model>.npz` keys `words`, `photo`, and one per language (`en`, …) (:117-128).
- `scripts/fetch_photos.py` :26-67 — how to read the ImageNet val parquet: `hf_hub_download(IMAGENET_REPO, f,
  repo_type="dataset", local_dir=DOWNLOAD_DIR / "imagenet_val")`; class names from
  `json.loads(file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]`; labels in
  column `label`; images in column `image` (`["bytes"]`), read per row group; 256x256, center crop to 224.
- `src/compare.py` — `center` :8, `cross_cosine` :12 (needs equal shapes), `similarity` :21, `correct_ranks` :27,
  `bootstrap_ci(values, n_boot, seed)` :45, `permutation_pvalue` :85 (p = (1 + ge) / (1 + n_perm) style).
- `src/conflict.py` — `derangement(n, seed)` :17.
- `src/config.py` — `ROOT` :11, `DATA_DIR` :12, `CORE_DIR` :30, `EMBEDDINGS_DIR` :31, `CLASS_NAMES_PATH` :35 (with
  its provenance comment :33-34, the pattern for a new data file), `PHOTO_MANIFEST` :39, `DOWNLOAD_DIR` :40,
  `IMAGENET_REPO` :43, `IMAGENET_VAL_FILES` :44, `PHOTOS_PER_CONCEPT = 20` :45, `IMG_SIZE` :47, `N_BOOT = 1000` :65,
  `SEED = 0` :66.
- `src/concepts.py` — `sample_concepts` :20 (seeded draw pattern to copy), `load_translations(lang)` :29.
- `src/embed.py` — `pick_device` :12, `load_encoder(model_key)` :68; encoder call `(N,224,224,3) uint8 → (N, D)`.
- `src/render.py` — `render_words(words, lang)` :32.
- `scripts/build_site.py` — `vlm()` :44 (pattern for a loader returning `None` when the CSV is missing), `main` :63.
- `site/template.html` — Part V panel `#vlmPanel` :202-211, its JS :416-426 (`lineChart`, `keyRow`), `/*DATA*/`
  marker must occur exactly once.
- `tests/test_vlm.py` — style for synthetic tests with a known answer (`test_layer_rows_*`). Tests never load a model.

## Data facts

- `data/paper_class_names.tsv`: 200 rows, `word, wnid, imagenet_index, category, class_name`. Contains `tank`
  (847), `pitcher` (725), `nail` (677); not `crane`, `mouse`, `bat`.
- `data/photos/manifest.json`: the 50 concepts (`concepts[].word`, `imagenet_index`), 20 photos each.
- ImageNet val parquet (`.downloads/imagenet_val/data/validation-0000{0,1}-of-00002.parquet`): 1,001 label names
  (the last is `none`); index 134 `crane`, 517 `crane2`, 639 `maillot, tank suit`, 673 `mouse, computer mouse`,
  677 `nail`, 725 `pitcher, ewer`, 847 `tank, army tank, …`, 981 `ballplayer, baseball player`; no `bat` class.
- The paper's vocabulary is **not in the repo** at ledger start. Source: github.com/gjoelbye/vision-word-semantics
  `lexicon/vocabulary.tsv` (MIT), commit `0651a533d6fe5cb19c007ce9fea9afb9822582ca`, 1,561 rows + header,
  columns `list, item, item_role, word, category, spelling_cluster, concreteness`; 1,289 rows outside `brands`
  and `pseudowords`. V02 commits it as `data/paper_vocabulary.tsv`.
- `legacy/data/vocab_en.json` is our own 265-word list, not the paper's. Do not use it.

## Cross-ledger file map (`.ledgers/qwen-lora/`)

| file | qwen-lora tasks | this ledger | rule |
|---|---|---|---|
| `SPEC.md` | Q01 (Part F), Q14 (status line) | V01, V08 | never in parallel with Q01 or Q14 |
| `FINDINGS.md`, `HANDOVER.md`, `README.md` | Q14 (Q04, Q08 README) | V08 | V08 not in parallel with Q14, Q04, Q08 |
| `scripts/build_site.py`, `site/template.html`, `site/index.html` | Q02 (conditional), Q14 | V08 | V08 not in parallel with Q02 or Q14 |
| `src/vlm.py`, `scripts/run_vlm.py`, `run_behaviour.py`, `run_conflict.py`, `tests/test_vlm.py` | Q02, Q10 | imported only | no conflict; re-run V05 tests after Q10 lands |
| `results/<user>/embeddings/vlm_qwen25_vl_3b.npz` | Q02 rewrites it (7 languages) | V07 reads `last__*_en`, `last__photo` | do not run V07 while Q02's `run_vlm` is writing |

Sibling ledgers seen on 2026-11-25 (written the same day, not yet committed; re-check their task files):

| file | other ledger tasks | this ledger | rule |
|---|---|---|---|
| `SPEC.md` | word-vectors W01; zeroshot-layers Z02, Z07 | V01, V08 | one SPEC editor at a time |
| `FINDINGS.md`, `scripts/build_site.py`, `site/template.html`, `site/index.html` | zeroshot-layers Z03, Z09 | V08 | V08 not in parallel with Z03 or Z09; section numbers: next free at merge time |

## Conventions

- **Fixed before seen.** Every method detail goes into `SPEC.md` before the run that produces its numbers. A
  change after seeing results is a new ADR, never a silent edit.
- **Tests on synthetic data** with a known answer, one test file per `src/` module. Tests must not download or
  load models; hook tests use tiny `torch.nn` modules.
- **Data hygiene**: no `.venv`, `*.npz`, weights, `.env` or caches committed; results only under your own
  `results/<user>/`; figures that show photos go to `results/*/core/nearest/`. The `verify-data-hygiene` skill was removed and ImageNet contact sheets / generated images are committed since 2026-11-25 (owner's PR #6, #7).
- **Experiments** (`.claude/skills/verify-experiment/SKILL.md`) and **write-ups**
  (`.claude/skills/verify-findings/SKILL.md`): run the matching skill before calling a task done.
- **Shared inputs** need team agreement: `data/paper_class_names.tsv`, `data/photos/manifest.json`,
  `N_CONCEPTS`/`SAMPLE_SEED`. A new data file (`data/paper_vocabulary.tsv`) is not a shared-input change.
- **Script shape**: module docstring with the command lines and what is written (see `scripts/run_conflict.py`
  :1-11), `--smoke` that writes nothing, `matplotlib.use("Agg")`, CSVs with `float_format="%.4f"`.
- **Git**: feature branch per task; merge into `main` only through a PR (README "Team rules"). Commit message
  `V{NN}: <title>`. No AI attribution lines in commits or PRs (owner rule).
- Style: plain short sentences in docs; tables for numbers; no marketing words (see `FINDINGS.md`).
