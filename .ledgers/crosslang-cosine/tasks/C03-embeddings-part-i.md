# C03 — Embeddings: Part I image models, 21 language pairs
REPO: this · Depends: C01, C02 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

First family, first slice: are the word-image embeddings of the same concept in two languages close, in
the three Part I image models (DINOv3-H, CLIP-B/16, untrained ViT-B)? Reads the saved Part I embeddings
only, no model run, no dependency on any other ledger. Creates the family script that C04 (Qwen LM
layers) and C05 (Qwen vision stages) extend.

## Before / After

| | Today | After this task |
|---|---|---|
| "Is DINOv3-H's Russian собака near its Arabic كلب?" | Unknown: Part I only ranks each language against English word images (`metrics.csv` `{lang}_en`) | `crosslang_embeddings.csv` row `model=dinov3_h, lang_a=ru, lang_b=ar` with top1, interval, centered and raw cosine of same vs different concepts |
| All language pairs at a glance | No figure | `crosslang/heatmap_embedding_<model>_pixels_final.png`: 7×7 rank-1 and gap per model |
| "Is it just spelling?" | Only a lang→English split for es and fr | `crosslang_embeddings_lookalike.csv`: en-es, en-fr, es-fr, ja-zh split into look-alike and not |
| The lang→English rows | In `metrics.csv` | Same `top1`, `ci_low`, `ci_high`, `median_rank`, `gap`, `match_cos` in the new CSV (checked); only `p` differs (1,000 vs 10,000 permutations, ADR-XL02) |

**Unchanged on purpose:** `scripts/run_core.py`, `metrics.csv`, `core_<model>.npz`, every Part I figure.

## Non-negotiables
- Read `EMBEDDINGS_DIR / f"core_{model}.npz"` for `model in ("dinov3_h", "clip_b16", "untrained_vitb")`;
  keys `words` and the 7 language keys, each `(50, D)`. Check `list(z["words"])` equals the manifest
  order (`PHOTO_MANIFEST` concepts), as `nn_decode.load_core` :45 does; raise otherwise.
- Score only with `src.crosslang.pair_rows` and `lookalike_rows`; rows get `output="embedding"`,
  `route="pixels"`, `readout=""`, `stage="final"`, `layer` empty. Columns in `src.crosslang.COLUMNS` order.
- The script rewrites the whole CSV from every source it implements whose input exists (`--sources`
  narrows it), so C04/C05 can add sources without losing these rows.
- No model download, no encoder: if an npz is missing, say which `run_core` command makes it and exit 1.

## Context (anchors)
- `scripts/run_core.py` — npz written at :128 (`np.savez(cache, words=words, **E)`); `PAIRS` :38 (the
  `{lang}_en` pairs); centered and raw rows :132-142 (`match_cos` = mean diagonal).
- `src/crosslang.py` (C02) — `pair_rows`, `lookalike_rows`, `plot_heatmap`, `COLUMNS`.
- `src/concepts.py` `load_translations(lang)` :29 — words per language for the look-alike split
  (English words = the manifest's `word`).
- `results/<user>/core/metrics.csv` — the consistency reference.

## Files touched
- `scripts/run_crosslang_embed.py` — create (docstring with commands; `--sources partI` with a source
  registry `SOURCES = {"partI": load_part_i}` that C04/C05 extend)
- `results/<user>/core/crosslang_embeddings.csv` — create
- `results/<user>/core/crosslang_embeddings_lookalike.csv` — create
- `results/<user>/core/crosslang/heatmap_embedding_{dinov3_h,clip_b16,untrained_vitb}_pixels_final.png` — create

## Steps
- [ ] Write the script: load the three npz files, check word order, build `E = {lang: z[lang]}` per model,
      `pair_rows(E)`, tag the rows, `lookalike_rows(E, words)`, write both CSVs and three heatmaps.
- [ ] Run it (seconds). Open the three heatmaps with Read.
- [ ] Run the `verify-experiment` skill.
- [ ] In `## Notes`: per model, mean top1 over the 8 clean ordered rows and over the 6 Latin ordered rows;
      untrained ViT-B's numbers as the floor; the look-alike vs not top1 for es-fr and ja-zh.

## Definition of done
- 3 models × 42 ordered rows = 126 rows with `stage = final`; the lang→en rows match `metrics.csv`.
- Look-alike CSV has 4 pairs × 2 groups × 3 models rows.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_crosslang_embed && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
from src.crosslang import COLUMNS
e = pd.read_csv(CORE_DIR / "crosslang_embeddings.csv")
assert list(e.columns[:len(COLUMNS)]) == list(COLUMNS), list(e.columns)
p = e[e.stage == "final"]
assert set(p.model) == {"dinov3_h", "clip_b16", "untrained_vitb"} and len(p) == 3 * 42, len(p)
assert ((p.cos_same - p.cos_diff) - p.gap).abs().max() < 1e-6
m = pd.read_csv(CORE_DIR / "metrics.csv")
for variant, col in (("centered", "cos_same"), ("raw", "cos_same_raw")):
    mv = m[(m.against == "en") & (m.variant == variant)]
    j = p[p.lang_b == "en"].merge(mv, left_on=["model", "lang_a"], right_on=["model", "lang"], suffixes=("", "_m"))
    assert len(j) == 18, len(j)
    assert (j[col] - j.match_cos).abs().max() < 1e-4, variant
    if variant == "centered":
        for c in ("top1", "ci_low", "ci_high", "median_rank", "gap"):
            assert (j[c] - j[c + "_m"]).abs().max() < 1e-4, c
l = pd.read_csv(CORE_DIR / "crosslang_embeddings_lookalike.csv")
assert len(l) == 3 * 4 * 2, len(l)
print(p.pivot_table(index="lang_a", columns="model", values="top1").round(2))
EOF
ls results/*/core/crosslang/heatmap_embedding_*_pixels_final.png | wc -l
```

Expected: tests pass; the run finishes in seconds; a 7 × 3 table of mean rank-1 per query language; `3`.

## Notes
