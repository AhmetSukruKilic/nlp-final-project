# C04 — Embeddings: Qwen LM layers 0–36, seven languages
REPO: this · Depends: C03, Q02 (qwen-lora-1-gate) · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Inside Qwen2.5-VL-3B's language model, at which layer do the seven language versions of one concept
come together? Uses the saved Part V states (Part V template, filler slot, no question), all 37 layers,
both read-outs, three routes. Needs Q02's 7-language rerun; no new Qwen job here. C05 adds the vision
stages; C06 does the same for the question prompt and the model's output.

## Before / After

| | Today | After this task |
|---|---|---|
| "At which layer does the image of 犬 meet the image of собака?" | Not measured; Part V has only `pixels_zh_text_en` and `pixels_en_text_zh` | `crosslang_embeddings.csv` rows `model=qwen25_vl_3b, stage=LM, route=pixels, layer=0..36` for all 42 ordered pairs |
| Typed words across languages | Not measured | `route=text` rows (typed A vs typed B) at every layer |
| Image of a word vs typed translation | zh↔en only | `route=pixels_text` rows for all 42 ordered pairs |
| A figure | None | `crosslang/qwen_lm_layers.png` (mean top1 per layer, one line per pair group) and 7×7 heatmaps at layer 36 and the best layer |

**Unchanged on purpose:** `vlm_qwen25_vl_3b.npz`, `vlm_layers.csv`, `src/vlm.py`, `scripts/run_vlm.py`;
the Part I rows already in `crosslang_embeddings.csv` (rewritten identically).

## Non-negotiables
- Start only when `.ledgers/qwen-lora-1-gate/STATE.md` row Q02 is `done` and the npz has all 7 languages
  (`last__pixels_ar` in `.files`). Never read the npz while Q02 or another `run_vlm` is running.
- Keys: `{readout}__pixels_{lang}`, `{readout}__text_{lang}`, readouts `last`, `mean`; arrays
  `(50, 37, 2048)`; check `list(z["words"])` equals the manifest order.
- Routes: `pixels` and `text` via `pair_rows`; `pixels_text` via `pair_rows_cross(Q=pixels, C=text)`.
  Rows: `output=embedding, model=qwen25_vl_3b, stage=LM, layer=0..36`.
- Layer 0 with read-out `last` is the same template token for every input: `layer_rows` returns NaN there;
  keep the NaN rows (as Part V does).
- Best layer by `src.crosslang.best_layer` on route `pixels`, readout `last` (ADR-XL04); write it in Notes.

## Context (anchors)
- `scripts/run_vlm.py` — npz written at :211 (`np.savez(cache, words=words, **H)`), `key_of` :41.
- `src/vlm.py` `layer_rows` :49 (NaN rule :60).
- `results/<user>/core/vlm_layers.csv` — rows `pair = pixels_zh_text_en`, `readout = last`: the
  consistency reference for our `route=pixels_text, lang_a=zh, lang_b=en` rows (same scorer, same states).
- `scripts/run_crosslang_embed.py` (C03) — add `"qwen_lm": load_qwen_lm` to `SOURCES`.
- `.ledgers/qwen-lora-1-gate/tasks/Q02-seven-language-baselines.md` — what Q02 changes.

## Files touched
- `scripts/run_crosslang_embed.py` — edit (source `qwen_lm`, layer figure, two heatmap layers)
- `results/<user>/core/crosslang_embeddings.csv` — regenerated (Part I rows identical + Qwen LM rows)
- `results/<user>/core/crosslang_embeddings_lookalike.csv` — regenerated (+ Qwen LM rows per layer)
- `results/<user>/core/crosslang/qwen_lm_layers.png` — create
- `results/<user>/core/crosslang/heatmap_embedding_qwen25_vl_3b_{pixels,text,pixels_text}_LM_L36.png`,
  `..._LM_L<best>.png` — create

## Steps
- [ ] Add the `qwen_lm` loader and rows; keep the Part I source untouched.
- [ ] Run it (about 5 minutes: 3 routes × 2 read-outs × 42 rows × 37 layers of 1,000 permutations).
- [ ] Draw `qwen_lm_layers.png`: x = layer 0-36, y = mean top1 (route pixels, readout last), lines for the
      three pair groups (all, clean, Latin) and a dashed chance line at 0.02; second panel the same for
      route `text`.
- [ ] Heatmaps at layer 36 and the best layer for the three routes (readout last).
- [ ] Open the figures with Read; run the `verify-experiment` skill.
- [ ] Notes: best layer, its mean top1 per group, layer-36 values, and where `text` and `pixels` differ.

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
