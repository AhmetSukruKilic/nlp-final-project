# Cross-language cosine ledger — REFERENCE (read this once, then you don't need to spelunk)

Single orientation doc for any agent executing a task. Verified against the codebase as of 2026-11-25
(branch `docs/ledgers-and-lanes` at `977f9c5`; `.venv/bin/python -m pytest -q tests` → 51 passed). If
reality diverges, trust the code and fix this file. For the Qwen model, machines and project conventions
in more depth read `.ledgers/qwen-lora/REFERENCE.md` (same repo, same rules).

## What the project is

HKU NLP course project. Part I: do image-only models (DINOv3-H, CLIP-B/16, untrained ViT-B) put a
rendered word and photos of the thing close together, in 7 languages? Part V: inside Qwen2.5-VL-3B, at
which layer does the image of a word meet the typed word and the photo? `FINDINGS.md` sections 1-10 hold
the numbers; section 6 is the 8-concept diffusion pilot. `SPEC.md` holds the method ("fixed before
seen"). This ledger asks a different question: for one concept, are the outputs for its 7 language
versions close to each other?

## Commands

```bash
.venv/bin/python -m pytest -q tests                        # 51 tests on 2026-11-25; never run pytest on legacy/
.venv/bin/python -m scripts.run_core --from-cache          # Part I from saved embeddings (no model)
.venv/bin/python -m scripts.run_vlm                        # Part V (Qwen job, owned by qwen-lora Q02)
.venv/bin/python -m scripts.build_site                     # rebuild site/index.html
.venv/bin/python -c "import numpy as np; from src.config import EMBEDDINGS_DIR as E; print(np.load(E/'core_dinov3_h.npz').files)"
```

Scripts this ledger adds (each with a docstring listing its commands): `scripts/run_crosslang_embed.py`
(`--sources partI qwen_lm qwen_stages`), `scripts/run_crosslang_text.py` (`--smoke`),
`scripts/run_crosslang_pictures.py` (`--stage bridge|picture`, `--smoke`),
`scripts/run_crosslang_compare.py`.

## Inputs on disk (owner's Mac, `results/ahmetsukrukilic/`, 2026-11-25)

| File | Keys and shapes | Made by |
|---|---|---|
| `embeddings/core_dinov3_h.npz` | `words` (50,), `photo`, `en`, `es`, `fr`, `ru`, `ar`, `ja`, `zh` each (50, 1280) | `scripts/run_core.py`:128 `np.savez(cache, words=words, **E)` |
| `embeddings/core_clip_b16.npz`, `core_untrained_vitb.npz` | same keys, (50, 768) | same |
| `embeddings/vlm_qwen25_vl_3b.npz` | `words`, `{last,mean}__pixels_{l}`, `{last,mean}__text_{l}` for l in en, es, ru, zh only; `{last,mean}__photo`; each (50, 37, 2048) | `scripts/run_vlm.py`:211; Q02 rewrites it with 7 languages |
| `embeddings/qwen_states_qwen25_vl_3b.npz` | created by C11 (ADR-XL11): `S0/S1/S2__pixels_{l}`, `S0/S1/S2__photo` (50, D); `{last,mean}__pixels_{l}`, `{last,mean}__text_{l}` (ADR-XL12), `{last,mean}__photo` (50, 37, 2048), 7 languages | `scripts/run_qwen_states.py` (C11); also read by qwen-lora Q15/Q16 |
| `embeddings/bridge_dinov3_h.npz` | `x` (4750, 1280), `y` (4750, 768) | `scripts/generate.py` `bridge_data` :68 |
| `core/metrics.csv` | Part I; rows `pair = {lang}_en`, `variant = centered/raw` are the lang→English word-image pairs | `run_core` |
| `core/vlm_layers.csv` | Part V; `readout, pair, lang, layer, top1, ci_*, median_rank, gap, p`; pairs `pixels_text`, `pixels_photo`, `text_photo`, `pixels_zh_text_en`, `pixels_en_text_zh` | `run_vlm` |
| `core/vlm_behaviour.csv` | `lang, route, ask, word, reply, correct, correct_en, hit_rank1`; en/es/ru/zh | `run_behaviour` |
| `core/generated/dinov3_h/{photo,en,es,ru,zh}/<word>.jpg` | 40 pilot pictures, 8 concepts, JPEG q90; committed | `generate.py --words ...` |

No `generated/dinov3_h/nn_decode/` PNGs exist on this machine (Uffe's are on his). Hugging Face cache holds
the unCLIP decoder (complete per `.ledgers/plans/diffusion-full-run.md`) and Qwen2.5-VL-3B.

## Key code anchors

- `src/compare.py` — `center` :8, `similarity(T, P, centered=True)` :21, `correct_ranks` :27,
  `match_gap` :37, `bootstrap_ci(values, n_boot, seed)` :45, `permutation_pvalue(S, n_perm, seed)` :85.
- `src/vlm.py` — `VLM_KEY` :25, `N_PERM_LAYER = 1000` :30, `layer_rows(Q, C)` :49 (Q, C `(n, layers, D)`;
  NaN row when a set does not vary), `VLM` :73, `__init__` :74 (float32, hooks: 37 states), `prompt` :98,
  `_inputs` :102, `states(images, slots, batch_size=16)` :109 → `{"last","mean"}: (N, 37, 2048)`,
  `lens(vectors)` :148 (final norm + `lm_head`, (N, 151936)), `reply(image, slot, max_new_tokens=12)` :163.
  **Read-only for this ledger** (Q02/Q10 own it).
- `scripts/run_behaviour.py` — `ASK` :34, `ASK["pixels", "english"]` = "What is the English word for what
  is written in this image? Answer with one word."; how `names_en` is built :86-90. Read-only.
- `src/behaviour.py` — `names_of(class_name, translations)` :17, `is_correct(reply, names)` :27.
- `src/spelling.py` — `spelling_similarity(word, english)` :24 (works for any two words; Han/kana count as letters).
- `scripts/run_core.py` — `LANGS` :36, `PAIRS` :38, `COGNATE = 0.5` :39, `load_photos` :42, the
  look-alike split :146-150. Read-only.
- `src/render.py` — `render_words(words, lang)` :32 → (50, 224, 224, 3) uint8.
- `src/concepts.py` — `load_translations(lang)` :29, `load_class_names` :13 (`class_name` = ImageNet synonyms).
- `src/config.py` — `CORE_DIR`, `EMBEDDINGS_DIR`, `LANG_NAMES` (7 languages, display order), `SCRIPTS`,
  `N_BOOT = 1000`, `SEED = 0`, `PHOTO_MANIFEST`.
- `scripts/generate.py` (owner's, read-only) — `load_decoder(device)` :47, `decoder_embed(pipe, images)` :59
  (docstring says 224 px; the feature extractor resizes any size), `bridge_data(key, test_indices, device,
  force)` :68 (**downloads models and photos if its cache is missing**), `fit_bridge(x, y)` :91,
  `to_decoder_space(v, b)` :114, `draw` :124, `classify` :135, `contact_sheet(words, columns, hit)` :146.
- `scripts/nn_decode.py` (Uffe's, read-only) — `load_core` :45, `picture_path(root, cond, word)` :75
  (`root/cond/word.png`), `draw_missing(todo, root, args, bridge, device)` :79 (`args` needs `.redraw`,
  `.steps`, `.size`; draws only missing PNGs), `label_pictures(paths, tested, device)` :98 → `label50`
  (index among the 50), `imagenet_top1`; directions built in `main` :182-184; picture root :185.
- `src/decode_eval.py` — `restricted_labels(logits, tested)` :33.
- `scripts/build_site.py` — one function per results section (`generated` :25, `vlm` :44), `main` :63;
  `site/template.html` has one `<section class="panel" id="...Panel" hidden>` per part.

## The 21 pairs and the look-alike groups

Languages in order: en, es, fr, ru, ar, ja, zh. Unordered pairs: `itertools.combinations` of that tuple
(21); ordered rows 42. Look-alike pairs (ADR-XL03): en-es (13 look-alike concepts of 50), en-fr (15),
es-fr (20), ja-zh (11), threshold `spelling_similarity >= 0.5`. Clean pairs: ru-en, ar-en, ja-en, zh-en.

## Machine and run rules

- Owner's Mac (Apple Silicon, MPS). Qwen in float32 uses about 15 GB; **one Qwen job at a time** across
  all ledgers (qwen-lora Q02/Q15/Q16, vlm-completion V04/V06, this ledger C06). Do not run the unCLIP decode
  (C08) at the same time as a Qwen job either.
- Anything longer than about 30 minutes runs in the background (`run_in_background`); wait for the
  notification, do not poll.
- unCLIP: about 11 s per 512 px picture on MPS.

## Conventions

- **Fixed before seen.** Method details live in `SPEC.md` section X (C01) and `DECISIONS.md` before the
  run. A change after seeing numbers is a new ADR.
- **Tests on synthetic data**, no model downloads in tests (`tests/test_compare.py`, `tests/test_vlm.py`
  show the style).
- **Data hygiene** (owner, PR #6/#7, 2026-11-25): the `verify-data-hygiene` skill was removed; ImageNet
  contact sheets and single generated images are committed. Never commit `.venv`, `*.npz`, weights,
  `.env`, caches. Results only under your own `results/<user>/` through `CORE_DIR`/`EMBEDDINGS_DIR`; never
  hard-code a user name. This ledger's ~400 single PNGs: see ADR-XL08 (proposed: not committed). Stage
  files by name; check `git status --porcelain` before every commit.
- **Experiments**: run the `verify-experiment` skill before calling a run task done; **write-ups**: run
  `verify-findings`.
- **Git**: feature branch; merge into `main` only through a PR. Commit message `C{NN}: <title>`. No AI
  attribution lines in commits or PRs (no `Co-Authored-By`, no "Generated with" footer).
- **Secrets**: never read or print `.env` or API keys. This ledger needs none.
- Style: plain short sentences, tables for numbers, no marketing words (see `FINDINGS.md`).
