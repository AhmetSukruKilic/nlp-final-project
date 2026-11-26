# Q06 — Dataset builder
REPO: this · Depends: Q03, Q05 · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

This task turns `split.tsv` + `names.tsv` into training and dev examples in the exact chat format Part V
uses (ADR-QL01, ADR-QL03, PLAN "Training contract"), plus a collate function that masks everything except
the answer. Q07 trains on it; nothing here touches the model weights.

## Before / After

| | Today | After this task |
|---|---|---|
| Training code asks for a batch | Nothing exists | `src.ft_dataset` yields processor inputs + `labels` with -100 everywhere except the answer tokens |
| What one example is | — | One image (word image or photo), one question, one answer, through `VLM.prompt`'s template |
| `data/finetune/` | split, names | + `examples_train.jsonl`, `examples_dev.jsonl` (gitignored) + `dataset_stats.json` (committed) |
| Arabic word images in 4 styles | Only Noto Sans Arabic exists | Serif, bold and handwriting-like Arabic fonts downloaded by `scripts/setup.sh` |

**Unchanged on purpose:** `src/vlm.py`, `src/render.py`, `scripts/run_rendering.py`'s `FONTS` (read
them, don't edit), the test photos in `data/photos/`.

## Non-negotiables
- Every prompt goes through `src.vlm.VLM.prompt`-equivalent logic: same `apply_chat_template` call with
  one `{"type": "image"}` and one text part, `add_generation_prompt=True`; the answer is appended after
  the generation prompt, followed by `<|im_end|>`. Write a test that the prefix tokens equal
  `processor.apply_chat_template(...)` for the same slot.
- Word-image question: `scripts/run_behaviour.py` `ASK["pixels", "english"]` imported, not retyped.
  Photo question: `"What is this called in {LANG_NAMES[x]}? Answer with the name only."`.
- Only `role` = `train` classes in `examples_train.jsonl`; only `dev` in `examples_dev.jsonl`. Only
  languages es, ru, ar. No class or photo of the 50 test concepts (assert by `imagenet_index`).
- Photos are referenced as `{"file": f, "row": r}` into the val parquet, never copied into the repo;
  center-crop 256 → 224 exactly as `scripts/fetch_photos.py` :51-63.

## Context (anchors)
- PLAN.md "Training contract": 8 word images per class per language (4 styles x 2 size rules), 8 photos
  per class per language drawn with `SEED`, 48 examples per train class.
- `scripts/run_rendering.py` — `FONTS` :36 (`sans`, `serif`, `bold`, `hand` for Latin/Cyrillic), `SIZE_RULES`
  :42, `size_of` :46.
- `src/render.py` — `render_word(text, font_path, font_size)` :13.
- `scripts/fetch_photos.py` :26-63 — parquet paths, class labels, row groups, crop.
- `src/vlm.py` — `VLM.prompt` :98, `VLM._inputs` :102.
- `scripts/setup.sh` :15-27 — `fetch url path` font downloads.

## Files touched
- `scripts/setup.sh` — edit (Arabic fonts: `NotoNaskhArabic-Regular.ttf` as serif, `NotoSansArabic-Bold.ttf`
  as bold, `ArefRuqaa-Regular.ttf` as hand, from notofonts / google/fonts like the existing lines)
- `src/ft_dataset.py` — create (`build_examples(split, names, seed)`, `ArabicFonts`/style table,
  `load_image(example)`, `encode(processor, example)`, `collate(processor, examples)`)
- `scripts/build_ft_dataset.py` — create (writes the two jsonl files and `dataset_stats.json`; `--preview N`
  saves a contact sheet of word images only to `results/<user>/core/ft_examples_words.png`)
- `tests/test_ft_dataset.py` — create
- `.gitignore` — edit (`data/finetune/*.jsonl`)
- `data/finetune/dataset_stats.json` — create

## Steps
- [x] Add the three Arabic font downloads to `scripts/setup.sh`; run only those `fetch` lines; check each
      renders every Arabic name in `names.tsv` (no tofu: compare glyph count with `font.getmask` width > 0).
- [x] Write `src/ft_dataset.py` and `scripts/build_ft_dataset.py`.
- [x] Tests (tiny, no model download: use the Qwen processor only if cached, else skip with a reason):
      (1) labels are -100 on every prompt and image token and equal the answer ids on the answer;
      (2) prompt prefix equals the chat template output; (3) no test-concept index in any example;
      (4) no fr/ja/zh/en example; (5) build is deterministic; (6) negative case — a dev class never in train.
- [x] Build; print counts per split, language and direction; write `dataset_stats.json`.
- [x] `--preview 24`; open the word-image sheet with Read (Latin, Cyrillic, Arabic, all four styles legible).
- [x] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- About 750 x 48 train and 50 x 48 dev examples (exact counts in `dataset_stats.json`).
- Collate output feeds straight into the Qwen model's forward with `labels`.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_ft_dataset && .venv/bin/python - <<'EOF'
import json
from src.concepts import sample_concepts
s = json.load(open("data/finetune/dataset_stats.json"))
print(s)
test = {c["imagenet_index"] for c in sample_concepts()}
for split in ("train", "dev"):
    ex = [json.loads(l) for l in open(f"data/finetune/examples_{split}.jsonl", encoding="utf-8")]
    assert not any(e["imagenet_index"] in test for e in ex), split
    assert {e["lang"] for e in ex} == {"es", "ru", "ar"}, split
    print(split, len(ex), "examples ok")
EOF
git check-ignore -q data/finetune/examples_train.jsonl && echo "jsonl ignored"
```

Expected: tests pass, stats printed, `train ... examples ok`, `dev ... examples ok`, `jsonl ignored`.

## Notes
2026-11-26 (HPClaude on DTU HPC):
- Code done: `src/ft_dataset.py` (`build_examples`, `PhotoStore`, `load_image`, `prompt`, `encode`, `collate`),
  `scripts/build_ft_dataset.py` (`--names`/`--out` for smoke builds only, `--preview N`),
  `tests/test_ft_dataset.py` (8 tests; the 3 processor tests run when the Qwen processor is cached:
  prompt prefix = Part V template, 64 image tokens, labels decode to exactly `answer + <|im_end|>`, padding
  labelled -100). The word question is a constant checked against `run_behaviour.ASK` by a test (importing
  the script at module level would pull in the model code).
- Arabic fonts added to `scripts/setup.sh` (Noto Naskh Arabic = serif, Noto Sans Arabic Bold = bold, Aref
  Ruqaa = hand) and downloaded; Pillow has raqm, so Arabic joins right to left.
- Photos per class and language: `np.random.default_rng([SEED, imagenet_index, lang_position])`, so a class's
  draw does not depend on the other classes.
- Smoke build from MUSE-only names (scratch, not committed): 6,464 train / 448 dev examples, 207 / 14 classes;
  the word-image sheet is legible in Latin, Cyrillic and Arabic, all 4 styles.
- **Seen on that sheet: MUSE picks the wrong sense for one-word names** ("safe" → безопасно (adverb) instead
  of сейф; "ski" → تزلج (skiing); "file" → ملف (computer file)), because MUSE gets the bare word without the
  ImageNet synonyms. Question to Uffe before Q05's real run: LLM for every name (MUSE only as a cross-check)?
- Real build waits for Q05's `names.tsv`.
2026-11-26 (Ahmet's Mac, real build from Q05's LLM `names.tsv`, commit 9468840):
- Fonts: the three Arabic downloads were missing on this Mac; fetched with setup.sh's own `fetch` lines.
- Build: train 33,824 examples / 706 classes (ar 5,624 + 5,624, es 5,640 + 5,640, ru 5,648 + 5,648, photo + word);
  dev 2,400 / 50 classes (400 per language and kind). Fewer than 706 × 48 because leak-dropped and empty cells
  give no example. sha256 train c032a9e4…, dev 7c9f91bf… (`dataset_stats.json`).
- Word styles balanced: sans/serif/bold/hand × lang/fixed size, 2,114 each.
- `--preview 24` sheet (`results/ahmetsukrukilic/core/ft_examples_words.png`) shows sans only (first 24); a
  separate check rendered each style for es/ru/ar: all legible, Arabic joined right to left. Seen: in the hand
  style long ru/ar words touch the right edge (Arabic ه slightly clipped in "هاتف محمول"). Not changed.
- Verification passed: 124 tests; stats printed; "train 33824 examples ok", "dev 2400 examples ok",
  "jsonl ignored". The jsonl files are gitignored: the HPC rebuilds them with `python -m scripts.build_ft_dataset`
  from the committed `names.tsv` (same seed, same sha256 expected).
