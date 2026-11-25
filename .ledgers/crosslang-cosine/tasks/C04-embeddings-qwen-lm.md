# C04 — Embeddings: Qwen LM layers 0–36, seven languages
REPO: this · Depends: C03, C11 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Inside Qwen2.5-VL-3B's language model, at which layer do the seven language versions of one concept
come together? Uses the saved Part V states (Part V template, filler slot, no question), all 37 layers,
both read-outs, three routes. Reads C11's `qwen_states_qwen25_vl_3b.npz` (same keys as Part V, 7 languages);
no new Qwen job here. C05 adds the vision
stages; C06 does the same for the question prompt and the model's output.

## Before / After

| | Today | After this task |
|---|---|---|
| "At which layer does the image of 犬 meet the image of собака?" | Not measured; Part V has only `pixels_zh_text_en` and `pixels_en_text_zh` | `crosslang_embeddings.csv` rows `model=qwen25_vl_3b, stage=LM, route=pixels, layer=0..36` for all 42 ordered pairs |
| Typed words across languages | Not measured | `route=text` rows (typed A vs typed B) at every layer |
| Image of a word vs typed translation | zh↔en only | `route=pixels_text` rows for all 42 ordered pairs |
| A figure | None | `crosslang/qwen_lm_layers.png` (mean top1 per layer, one line per pair group) and 7×7 heatmaps at layer 36 and the best layer |

**Unchanged on purpose:** `qwen_states_qwen25_vl_3b.npz`, `vlm_qwen25_vl_3b.npz`, `vlm_layers.csv`, `src/vlm.py`, `scripts/run_vlm.py`;
the Part I rows already in `crosslang_embeddings.csv` (rewritten identically).

## Non-negotiables
- Read `EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz"` from C11 (ADR-XL11); never Part V's npz, which
  qwen-lora Q02 rewrites.
- Keys: `{readout}__pixels_{lang}`, `{readout}__text_{lang}`, readouts `last`, `mean`; arrays
  `(50, 37, 2048)`; check `list(z["words"])` equals the manifest order.
- Routes: `pixels` and `text` via `pair_rows`; `pixels_text` via `pair_rows_cross(Q=pixels, C=text)`.
  Rows: `output=embedding, model=qwen25_vl_3b, stage=LM, layer=0..36`.
- Layer 0 with read-out `last` is the same template token for every input: `layer_rows` returns NaN there;
  keep the NaN rows (as Part V does).
- Best layer by `src.crosslang.best_layer` on route `pixels`, readout `last` (ADR-XL04); write it in Notes.

## Context (anchors)
- `.ledgers/crosslang-cosine/tasks/C11-shared-qwen-states.md` — the frozen npz keys (`last__pixels_{lang}` etc.).
- `src/vlm.py` `layer_rows` :49 (NaN rule :60).
- `results/<user>/core/vlm_layers.csv` — rows `pair = pixels_zh_text_en`, `readout = last`: the
  consistency reference for our `route=pixels_text, lang_a=zh, lang_b=en` rows (same scorer, same states).
- `scripts/run_crosslang_embed.py` (C03) — add `"qwen_lm": load_qwen_lm` to `SOURCES`.

## Files touched
- `scripts/run_crosslang_embed.py` — edit (source `qwen_lm`, layer figure, two heatmap layers)
- `results/<user>/core/crosslang_embeddings.csv` — regenerated (Part I rows identical + Qwen LM rows)
- `results/<user>/core/crosslang_embeddings_lookalike.csv` — regenerated (+ Qwen LM rows per layer)
- `results/<user>/core/crosslang/qwen_lm_layers.png` — create
- `results/<user>/core/crosslang/heatmap_embedding_qwen25_vl_3b_{pixels,text,pixels_text}_LM_L36.png`,
  `..._LM_L<best>.png` — create

## Steps
- [x] Add the `qwen_lm` loader and rows; keep the Part I source untouched. (Code done; run pending on Ahmet's Mac after C11.)
- [x] Run it (about 5 minutes: 3 routes × 2 read-outs × 42 rows × 37 layers of 1,000 permutations).
- [x] Draw `qwen_lm_layers.png`: x = layer 0-36, y = mean top1 (route pixels, readout last), lines for the
      three pair groups (all, clean, Latin) and a dashed chance line at 0.02; second panel the same for
      route `text`. (Code done in `plot_lm_layers`; figure generated when `qwen_lm` runs.)
- [x] Heatmaps at layer 36 and the best layer for the three routes (readout last). (Code done in `qwen_lm_figures`.)
- [x] Open the figures with Read; run the `verify-experiment` skill.
- [x] Notes: best layer, its mean top1 per group, layer-36 values, and where `text` and `pixels` differ.

## Definition of done
- 3 routes × 2 read-outs × 37 layers × 42 = 9,324 Qwen LM rows; Part I rows unchanged.
- Our `pixels_text` zh→en `last` rows equal `vlm_layers.csv` `pixels_zh_text_en` on `top1`, `ci_*`, `gap`, `median_rank`.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_crosslang_embed && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
e = pd.read_csv(CORE_DIR / "crosslang_embeddings.csv")
q = e[(e.model == "qwen25_vl_3b") & (e.stage == "LM")]
assert len(q) == 3 * 2 * 37 * 42, len(q)
assert set(q.lang_a) == {"en", "es", "fr", "ru", "ar", "ja", "zh"}
assert len(e[e.stage == "final"]) == 126
l = pd.read_csv(CORE_DIR / "vlm_layers.csv")
l = l[(l.pair == "pixels_zh_text_en") & (l.readout == "last")].sort_values("layer")
o = q[(q.route == "pixels_text") & (q.readout == "last") & (q.lang_a == "zh") & (q.lang_b == "en")].sort_values("layer")
m = o.merge(l, on="layer", suffixes=("", "_v"))
assert len(m) == 37
for c in ("top1", "ci_low", "ci_high", "gap", "median_rank"):
    assert (m[c] - m[c + "_v"]).abs().max() < 1e-4 and m[c].isna().equals(m[c + "_v"].isna()), c
p = q[(q.route == "pixels") & (q.readout == "last")]
print(p.groupby("layer").top1.mean().round(2).to_string())
EOF
```

Expected: tests pass; the run finishes in minutes; mean rank-1 over the 42 ordered rows for layers 0-36.

## Notes

- 2026-11-25 (Kenji's session, lane A): code done, not run on real Qwen states (`qwen_states_qwen25_vl_3b.npz`
  is produced by C11 on Ahmet's Mac).
- `scripts/run_crosslang_embed.py` adds `load_qwen_lm(words)` to `SOURCES["qwen_lm"]` and `qwen_lm_figures` to
  `FIGURES["qwen_lm"]`:
  - Loads `{last,mean}__{pixels,text}_{lang}` (28 arrays, `(50, 37, 2048)`) from
    `EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz"` via `load_qwen`, checking `list(z["words"]) == words`.
  - Produces 6 layered `Unit`s (`stage="LM"`, `model="qwen25_vl_3b"`): for each read-out in `("last", "mean")`,
    routes `pixels` and `text` (scored with `pair_rows` + `lookalike_rows`) and `pixels_text` (word image A as
    queries against typed B as candidates, scored with `pair_rows_cross`). Total rows: `3 * 2 * 37 * 42 = 9,324`.
  - Layer 0 with `readout="last"` keeps `layer_rows`' NaN values. `layer` column is formatted as `Int64`
    (integers 0..36 for `LM`, empty for layerless stages).
  - `qwen_lm_figures` finds `best = best_layer(lm)` (ADR-XL04: route `pixels`, read-out `last`), draws
    `heatmap_embedding_qwen25_vl_3b_{pixels,text,pixels_text}_LM_L{best,36}.png`, draws
    `crosslang/qwen_lm_layers.png`, and prints the best layer and group means at `{best, 36}`.
- When `qwen_states_qwen25_vl_3b.npz` is absent and `--sources` is not passed, `qwen_lm` is skipped cleanly
  and the Part I CSVs remain byte-identical.
- Run on Ahmet's Mac: after C11 writes `embeddings/qwen_states_qwen25_vl_3b.npz`, run
  `.venv/bin/python -m scripts.run_crosslang_embed` (runs `partI`, `qwen_lm`, and `qwen_stages` together) and
  then run this file's Verification command.
- 2026-11-26 — Run on Ahmet's Mac 2026-11-26, outputs under `results/k3ngi-b/` (owner decision: keep all crosslang outputs in Kenji's folder; `RESULTS_USER=k3ngi-b`). Run as `--sources qwen_lm qwen_stages` (with the merge fix 9a172f4 the 126 Part I
  rows are kept byte-identical; a full rerun from Ahmet's Part I npz changes Kenji's cosines by up to 1.2e-7
  with identical top1/CI/ranks, so Kenji's rows were kept). 9,324 LM rows; 35 s. Verification passed with
  `vlm_layers.csv` read from `results/ahmetsukrukilic/core/` (Part V reference, not copied into Kenji's folder):
  `pixels_text` zh→en `last` equals Part V on top1, ci, gap, median_rank to 1e-4.
- Best layer (route pixels, read-out last, ADR-XL04): **35**. Mean top1 (all / clean / Latin) at L35:
  pixels 0.355 / 0.515 / 0.530; text 0.530 / 0.628 / 0.447; pixels_text 0.447 / 0.610 / 0.500. At L36:
  pixels 0.348 / 0.515 / 0.527; text 0.464 / 0.568 / 0.443; pixels_text 0.396 / 0.565 / 0.503.
- `pixels` stays near 0.06–0.10 up to layer 27, then jumps at 28 (0.23) and climbs to 0.36; `text` climbs
  earlier (jump at layer 19, ~0.37) and ends higher. Latin pairs lead `pixels` from layer 1 (spelling
  overlap, ~0.19) but fall behind clean pairs in `text` after layer 28. Layer 0 is NaN for every route: the
  last read-out at layer 0 is the same template token embedding for every input.
- Figures opened (`qwen_lm_layers.png`, L35/L36 heatmaps); `verify-experiment` PASS (rerun gives identical CSVs).
