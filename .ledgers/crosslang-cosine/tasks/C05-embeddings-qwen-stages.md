# C05 — Embeddings: Qwen vision stages S0–S2
REPO: this · Depends: C03, C11 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Before the language model: do Qwen's patch embeddings (S0), vision encoder (S1) and merger (S2) already
put two language versions of one concept close? C11 extracts those states; this task scores all 21 pairs
from C11's npz. No new Qwen job. (qwen-lora Q15 scores the same arrays, X vs English only, for its gate.)

## Before / After

| | Today | After this task |
|---|---|---|
| "Does Qwen's vision encoder already link 犬 and 狗?" | Unknown; after Q15 only X vs English is scored | `crosslang_embeddings.csv` rows `stage ∈ {S0, S1, S2}`, all 42 ordered pairs |
| Q15's `pixels_X_pixels_en` rows | Only in `vlm_stages.csv`, once Q15 runs | Our `lang_b = en` rows equal them (checked when `vlm_stages.csv` exists) |
| Heatmaps | None | `crosslang/heatmap_embedding_qwen25_vl_3b_pixels_{S0,S1,S2}.png` |

**Unchanged on purpose:** C11's npz; Q15's outputs (`vlm_stages*.csv`, `vlm_gate.csv`), `src/vlm_stages.py`;
the Part I and Qwen LM rows already in `crosslang_embeddings.csv`.

## Non-negotiables
- Read `S0__pixels_{lang}`, `S1__pixels_{lang}`, `S2__pixels_{lang}` from C11's
  `qwen_states_qwen25_vl_3b.npz` (frozen keys, ADR-XL11).
- Rows: `output=embedding, model=qwen25_vl_3b, route=pixels, readout=""` (C11 mean-pools patches),
  `stage ∈ {S0, S1, S2}`, `layer` empty. Scorer `pair_rows` only.

## Context (anchors)
- `.ledgers/crosslang-cosine/tasks/C11-shared-qwen-states.md` — how S0/S1/S2 are pooled, the npz keys.
- `.ledgers/qwen-lora-1-gate/tasks/Q15-stage-diagnostic-base.md` (optional cross-check) — the
  `vlm_stages.csv` columns (`stage, layer, pair, lang, n, top1, ci_low, ci_high, median_rank, gap, p,
  cos_match, cos_other, cos_match_raw, cos_other_raw`) and `pair = pixels_X_pixels_en`.
- `scripts/run_crosslang_embed.py` (C03, C04) — add `"qwen_stages": load_qwen_stages` to `SOURCES`.

## Files touched
- `scripts/run_crosslang_embed.py` — edit (source `qwen_stages`, three heatmaps)
- `results/<user>/core/crosslang_embeddings.csv` — regenerated (+ 3 × 42 rows)
- `results/<user>/core/crosslang_embeddings_lookalike.csv` — regenerated (+ stage rows)
- `results/<user>/core/crosslang/heatmap_embedding_qwen25_vl_3b_pixels_{S0,S1,S2}.png` — create

## Steps
- [x] Add the loader and rows; run the script (seconds plus the existing sources). (Code done in `load_qwen_stages`; run pending on Ahmet's Mac after C11.)
- [x] Open the three heatmaps with Read; run the `verify-experiment` skill.
- [x] Notes: mean top1 per stage for the three pair groups; compare with C04's layer 0 and best layer.

## Definition of done
- 126 rows with `stage ∈ {S0, S1, S2}`; if Q15 has run, X→en rows equal its `pixels_X_pixels_en` rows.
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
if (CORE_DIR / "vlm_stages.csv").exists():  # Q15 ran: cross-check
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

- 2026-11-25 (Kenji's session, lane A): code done, not run on real Qwen states (`qwen_states_qwen25_vl_3b.npz`
  is produced by C11 on Ahmet's Mac).
- `scripts/run_crosslang_embed.py` adds `load_qwen_stages(words)` to `SOURCES["qwen_stages"]`:
  - Loads `{S0,S1,S2}__pixels_{lang}` (21 arrays, `(50, 1280)` for S0/S1 and `(50, 2048)` for S2) from
    `EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz"` via `load_qwen`, checking `list(z["words"]) == words`.
  - Returns 3 layerless `Unit`s (`model="qwen25_vl_3b"`, `route="pixels"`, `readout=""`, `stage in ("S0", "S1", "S2")`).
  - Scored in the generic loop with `pair_rows` (3 × 42 = 126 rows) and `lookalike_rows` (3 × 4 × 2 = 24 rows),
    and draws `crosslang/heatmap_embedding_qwen25_vl_3b_pixels_{S0,S1,S2}.png`.
- Run on Ahmet's Mac: after C11 writes `embeddings/qwen_states_qwen25_vl_3b.npz`, run
  `.venv/bin/python -m scripts.run_crosslang_embed` and then run this file's Verification command.
- 2026-11-26 — Run on Ahmet's Mac 2026-11-26, outputs under `results/k3ngi-b/` (owner decision: keep all crosslang outputs in Kenji's folder; `RESULTS_USER=k3ngi-b`). Same run as C04 (126 stage rows, 24 look-alike rows). Verification passed;
  `vlm_stages.csv` does not exist yet (Q15 not run), so the Q15 cross-check was skipped as the command allows.
- Mean top1 (all / clean / Latin): S0 0.045 / 0.030 / 0.153; S1 0.110 / 0.110 / 0.233; S2 0.220 / 0.255 /
  0.380. For comparison C04 LM layer 1 (layer 0 is NaN) ≈ 0.06 all, best layer 35 0.355 / 0.515 / 0.530; DINOv3-H
  final 0.119 / 0.098 / 0.383. S2 (the merger output the LM receives) already beats DINOv3-H on all and
  clean pairs; the LM loses most of that agreement in layers 1–27 and recovers it after layer 28.
- S2 heatmap: strongest es↔fr (0.46/0.48) and ja↔zh (0.36/0.32); Arabic rows lowest (0.06–0.22).
