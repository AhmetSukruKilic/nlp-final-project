# C05 — Embeddings: Qwen vision stages S0–S2
REPO: this · Depends: C03, Q15 (qwen-lora-1-gate) · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Before the language model: do Qwen's patch embeddings (S0), vision encoder (S1) and merger (S2) already
put two language versions of one concept close? Q15 saves those states and scores each language against
English; this task scores all 21 pairs with the same metric, from Q15's saved arrays. No new Qwen job.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does Qwen's vision encoder already link 犬 and 狗?" | Unknown; after Q15 only X vs English is scored | `crosslang_embeddings.csv` rows `stage ∈ {S0, S1, S2}`, all 42 ordered pairs |
| Q15's `pixels_X_pixels_en` rows | Only in `vlm_stages.csv` | Reproduced exactly by our `lang_b = en` rows (checked) |
| Heatmaps | None | `crosslang/heatmap_embedding_qwen25_vl_3b_pixels_{S0,S1,S2}.png` |

**Unchanged on purpose:** Q15's outputs (`vlm_stages*.csv`, `vlm_gate.csv`, the stages npz), `src/vlm_stages.py`;
the Part I and Qwen LM rows already in `crosslang_embeddings.csv`.

## Non-negotiables
- Start only when `.ledgers/qwen-lora-1-gate/STATE.md` row Q15 is `done`.
- Q15's task file does not fix the npz key names. Print `np.load(EMBEDDINGS_DIR /
  "vlm_stages_qwen25_vl_3b.npz").files`, map each (stage, language) word-image array to `(50, D)` (or
  `(50, 1, D)`), and write the mapping in `## Notes`. If the npz lacks per-language word-image arrays for
  all 7 languages at S0, S1, S2, set this task `blocked` and write what is missing in STATE.md.
- Rows: `output=embedding, model=qwen25_vl_3b, route=pixels, readout=""` (Q15 mean-pools patches),
  `stage ∈ {S0, S1, S2}`, `layer` empty. Scorer `pair_rows` only.

## Context (anchors)
- `.ledgers/qwen-lora-1-gate/tasks/Q15-stage-diagnostic-base.md` — how S0/S1/S2 are pooled, the
  `vlm_stages.csv` columns (`stage, layer, pair, lang, n, top1, ci_low, ci_high, median_rank, gap, p,
  cos_match, cos_other, cos_match_raw, cos_other_raw`) and `pair = pixels_X_pixels_en`.
- `scripts/run_crosslang_embed.py` (C03, C04) — add `"qwen_stages": load_qwen_stages` to `SOURCES`.

## Files touched
- `scripts/run_crosslang_embed.py` — edit (source `qwen_stages`, three heatmaps)
- `results/<user>/core/crosslang_embeddings.csv` — regenerated (+ 3 × 42 rows)
- `results/<user>/core/crosslang_embeddings_lookalike.csv` — regenerated (+ stage rows)
- `results/<user>/core/crosslang/heatmap_embedding_qwen25_vl_3b_pixels_{S0,S1,S2}.png` — create

## Steps
- [ ] Read the npz keys; write the mapping into Notes.
- [ ] Add the loader and rows; run the script (seconds plus the existing sources).
- [ ] Open the three heatmaps with Read; run the `verify-experiment` skill.
- [ ] Notes: mean top1 per stage for the three pair groups; compare with C04's layer 0 and best layer.

## Definition of done
- 126 rows with `stage ∈ {S0, S1, S2}`; X→en rows equal Q15's `pixels_X_pixels_en` rows.
- Earlier rows (Part I, Qwen LM) unchanged in count.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_crosslang_embed && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
e = pd.read_csv(CORE_DIR / "crosslang_embeddings.csv")
s = e[e.stage.isin(["S0", "S1", "S2"])]
assert len(s) == 3 * 42, len(s)
assert len(e[e.stage == "final"]) == 126 and len(e[e.stage == "LM"]) in (0, 9324)  # 0 if C04 not yet run
v = pd.read_csv(CORE_DIR / "vlm_stages.csv")
v = v[v.pair.astype(str).str.endswith("_pixels_en") & v.stage.isin(["S0", "S1", "S2"])]
m = s[s.lang_b == "en"].merge(v, left_on=["stage", "lang_a"], right_on=["stage", "lang"], suffixes=("", "_q"))
assert len(m) == 18, len(m)
for c in ("top1", "gap"):
    assert (m[c] - m[c + "_q"]).abs().max() < 1e-4, c
assert (m.cos_same - m.cos_match).abs().max() < 1e-4
print(s.groupby("stage").top1.mean().round(3))
EOF
```

Expected: tests pass; three mean rank-1 values, one per stage.

## Notes
