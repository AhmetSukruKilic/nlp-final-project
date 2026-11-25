# Z08 — C run: zero-shot classification and retrieval
REPO: this · Depends: Z04, Z05, Z06, Z07 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" — the run: classification,
retrieval, baselines, `zeroshot.csv` and the per-class F1 list.

Embed the 4,000 test photos, the 4,000 centering photos and the rendered labels with the three models;
run CLIP's text encoder as the normal-way baseline; score both directions with `src/zeroshot.py`.

## Before / After

| | Today | After this task |
|---|---|---|
| "Can DINOv3-H classify a photo from an image of its written name, in es/fr/ru?" | unanswered | `zeroshot.csv`: top-1/top-5/MRR/macro P/R/F1 (photo → label) and mAP/P@10 (label → photo) per model x label language x class set |
| Against CLIP used the normal way | — | `clip_b16`, `label_kind = clip_text` rows on the same class sets |
| Which classes fail | — | `zeroshot_per_class.csv`: per-class P/R/F1 and top confusion |
| Coverage | — | `zeroshot_labels.csv` |

**Unchanged on purpose:** Part I outputs (`metrics.csv` etc.), `data/photos/`, both manifests, the label
table, `src/embed.py` (default path), `src/zeroshot.py` (only if a bug is found — then add a test).

## Non-negotiables
- SPEC C as amended by Z07 governs; any detail not there needs an ADR before the run.
- Pixels only via `read_rows` (Z05) from the parquet; no image file written; no figure with photos.
- No test photo or test class in the centering mean (assert it from the manifest).
- Embedding caches only under `EMBEDDINGS_DIR` (gitignored).
- Long runs in the background (DINOv3-H about 7 images/s: 8,000 photos ≈ 20 minutes).

## Context (anchors)
- `scripts/build_zeroshot_photos.py` — `read_rows` (Z05); `data/zeroshot/manifest.json` (`test`, `centering`).
- `data/zeroshot/labels.tsv` (Z06); `src/render.py` `render_words(words, lang)` :32.
- `src/zeroshot.py` (Z04) — `cosine`, `center_on`, `photo_to_label`, `label_to_photo`, `chance_top1`.
- `src/embed.py` — `load_encoder(key)` :68; `enc(images)` default path (pre-norm class token).
- CLIP text baseline (ADR-ZL07): `transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch16")`,
  `CLIPProcessor`; `get_image_features`, `get_text_features`; prompt `"a photo of a {word}."`; raw cosine.
  Image preprocessing through the processor from the same 224 crops.
- `src/config.py` — `CORE_DIR` :30, `EMBEDDINGS_DIR` :31, `MODELS` :80.
- PLAN.md "Data and output contract" and "Metrics (C)"; ADR-ZL05 class sets: `all` (English only) and
  `covered_<l>` for l in es, fr, ru (English and `l` labels both scored there).

## Files touched
- `scripts/run_zeroshot.py` — create (CLI `--models`, `--from-cache`, `--smoke` = 10 classes; docstring
  with command, outputs, gitignored caches)
- `src/zeroshot.py` — edit (only if a bug shows up; with a test)
- `tests/test_zeroshot.py` — edit (only with the above)
- `results/<user>/core/zeroshot.csv`, `zeroshot_per_class.csv`, `zeroshot_labels.csv` — create
- `results/<user>/embeddings/zeroshot_<model>.npz`, `zeroshot_center_<model>.npz`, `zeroshot_clip_text.npz`
  — create (gitignored)

## Steps
- [ ] Load manifest and labels; assert centering classes ∩ paper classes = ∅; build class sets
      (`all`, `covered_es`, `covered_fr`, `covered_ru`).
- [ ] Per model (`dinov3_h`, `clip_b16`, `untrained_vitb`): embed test photos class by class and centering
      photos (cache both), render and embed labels for en/es/fr/ru (cache); `--from-cache` skips encoding.
- [ ] For each model x label language x class set: photo vectors minus centering mean; labels centered on
      their candidate mean; `S = cosine`; `photo_to_label` and `label_to_photo`; one row per direction;
      per-class rows into `zeroshot_per_class.csv` (`top_confusion` as the class `word`).
- [ ] CLIP text baseline: projected image features of the test photos, text features of the English
      prompts; rows with `label_kind = clip_text`, `label_lang = en`, on every class set.
- [ ] Write the three CSVs (`float_format="%.4f"`), print a pivot of photo → label top-1 by model x
      language with chance.
- [ ] `--smoke` with `untrained_vitb`, then the full run in the background.
- [ ] Sanity: `clip_text` top-1 on `all` should be well above chance (CLIP-B/16 is a strong zero-shot
      classifier on ImageNet classes); if near chance, the feature pipeline is wrong — stop and fix.
- [ ] Run `verify-experiment` (determinism: `--from-cache` twice, identical CSVs), then
      check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged). Record headline numbers and coverage in `## Notes`.

## Definition of done
- `zeroshot.csv` has rows for 3 models x {en on all + en/es/fr/ru on each covered set} x 2 directions, plus
  the `clip_text` rows; per-class list and coverage saved.
- SPEC's 13 columns first, then `classes, n_classes, chance_top1`.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
Z = pd.read_csv(CORE_DIR / "zeroshot.csv")
spec = ["model", "label_lang", "label_kind", "direction", "n", "top1", "top5", "mrr", "macro_p", "macro_r",
        "macro_f1", "map", "p_at_10"]
assert list(Z.columns) == spec + ["classes", "n_classes", "chance_top1"], list(Z.columns)
r = Z[Z.label_kind == "rendered"]
assert set(r.model) == {"dinov3_h", "clip_b16", "untrained_vitb"} and set(r.label_lang) == {"en", "es", "fr", "ru"}
assert set(Z.direction) == {"photo_to_label", "label_to_photo"}
a = Z[(Z.classes == "all") & (Z.direction == "photo_to_label")]
assert (a.n == 4000).all() and (a.n_classes == 200).all() and (abs(a.chance_top1 - 1 / 200) < 1e-9).all()
c = Z[(Z.label_kind == "clip_text") & (Z.classes == "all") & (Z.direction == "photo_to_label")]
assert len(c) == 1 and c.top1.iloc[0] > 0.2, c
P = pd.read_csv(CORE_DIR / "zeroshot_per_class.csv")
assert {"word", "precision", "recall", "f1", "top_confusion"} <= set(P.columns)
print(Z[Z.direction == "photo_to_label"].pivot_table(index=["model", "label_kind"], columns=["label_lang", "classes"], values="top1").round(3).to_string())
EOF
```

Expected: tests pass, then the top-1 pivot table.

## Notes
