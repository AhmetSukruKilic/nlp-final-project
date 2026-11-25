# Q15 — Stage diagnostic on the base model
REPO: this · Depends: Q02 · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think

> so based on these how do we need to update @.ledgers/qwen-lora/ ledger

When a language fails in Qwen, this task says at which stage: the pixels (S0), the vision encoder (S1),
the merger (S2), the language-model layers (S3) or the text reply (S4). Same score at every stage, all 7
languages, base model only (ADR-QL13). It is the **gate** for training (ADR-QL14): its per-language verdict
decides whether Q09 trains run A (LM LoRA), run B (vision LoRA), both, or neither. Q16 repeats it on the
adapters.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does Qwen's vision encoder already put a Spanish word near its photos?" | Unknown: only LM layers and replies were ever measured | `vlm_stages.csv` row: stage S1, `pair = pixels_photo`, `lang = es`, rank-1 with interval |
| "Where does Russian lose its meaning?" | Guess | One line per language in `vlm_stages.png` across S0 → S4; the drop is visible |
| "Do the languages agree with each other inside the model?" | Only LM layers, en↔zh (Part V cross-language pairs) | `pair = pixels_X_pixels_en` at every stage for all 6 non-English languages |
| Raw cosine numbers | Not comparable across stages | Rank-1 among 50, centered cosine gap and permutation p per stage, plus the mean cosine of right pairs and of wrong pairs, centered and raw |
| "Should we train, and which run?" | Decided blind | `vlm_gate.csv`: one verdict per trained language (es, ru, ar) by ADR-QL14's table |

**Unchanged on purpose:** `src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py`, every existing
`vlm_*` output file. This task only reads Q02's saved states and CSVs and adds new files.

## Non-negotiables
- Score with `src.vlm.layer_rows` (centering, rank-1, bootstrap interval, gap, permutation p) — one call per
  stage with arrays shaped `(n, 1, D)`; no new scoring code. S3 rows come from Q02's saved
  `vlm_qwen25_vl_3b.npz` (`last__pixels_{lang}`, `last__photo`), S4 rows from Q02's
  `vlm_behaviour_summary.csv` (`correct` for `read`, `correct_en` for `english`, route `pixels`).
- S0–S2 come from vision-only forward passes: `vlm.model.model.visual(pixel_values, grid_thw=...)` with
  forward hooks on `visual.patch_embed` (S0) and on `visual` itself (`last_hidden_state` = S1,
  `pooler_output` = S2). Do not run the language model for these stages.
- Pool per image: S0/S1 mean over that image's 256 patch rows, S2 mean over its 64 merged rows.
  **Trap:** S0/S1 rows are in window-attention order (`get_vision_window_index`, modeling file :441), S2 is
  re-ordered back (:479-480). Assert in code that each image's rows stay inside its own contiguous slice
  (compute the window index for the batch's `grid_thw` and check no index crosses an image boundary);
  the mean is then order-free.
- Photo side: mean over each concept's 20 photos of the pooled per-photo vector (same as Part V's photo
  mean, but per stage).
- Cosine columns per row: `cos_match`, `cos_other` (centered; their difference equals `gap`) and
  `cos_match_raw`, `cos_other_raw` (no centering). Compute them from the same matrices `layer_rows` uses
  (`src.compare.similarity(..., centered=True/False)`), diagonal mean vs off-diagonal mean.
- Verdicts follow ADR-QL14's table exactly, using `pair = pixels_photo`, S3 at the language's best layer
  (last-token read-out) and S4 `english`. "Near chance" = the 95% interval includes 0.02; "below
  English" = the language's upper bound is below English's lower bound. Write the rule in code
  (`gate_verdict(rows, lang) -> str`) so the verdict is reproducible, not judged by eye.

## Context (anchors)
- `src/vlm.py` — `layer_rows` :49 (scoring), `VLM.__init__` :74 (model, processor; `self.model.model.visual`
  is the vision tower), `VLM._inputs` :102 (how images become `pixel_values` + `image_grid_thw`).
- `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py` (transformers 5.23 in `.venv`): vision forward
  :440-485 (window index :441, `patch_embed` :452, blocks :462, merger + reverse :479-480, returns
  `last_hidden_state` and `pooler_output`); `Qwen2_5_VLPatchMerger` :180.
- `scripts/run_vlm.py` — how word images and photos are built (`render_words`, `load_photos`), `LANGS` (7
  after Q02), npz key names (`{readout}__{route}_{lang}`, `{readout}__photo`).
- `scripts/run_behaviour.py` — `vlm_behaviour_summary.csv` columns (`lang, route, ask, n, correct, ...`).
- `src/compare.py` — `similarity`, `correct_ranks`, `bootstrap_ci`, `match_gap`, `permutation_pvalue`.
- Q02 must be merged first: it produces the 7-language npz and behaviour summary this task reads.

## Files touched
- `src/vlm_stages.py` — create (`vision_stage_states(vlm, images, batch_size) -> {"S0","S1","S2": (N, D)}`,
  `check_window_slices(grid_thw, ...)`, `stage_rows(states, photo_states, en_states) -> list[dict]`)
- `scripts/run_stages.py` — create (docstring with commands; `--smoke` = 3 concepts, writes nothing)
- `tests/test_vlm_stages.py` — create
- `results/<user>/core/vlm_stages.csv` — create (`stage, layer, pair, lang, n, top1, ci_low, ci_high,
  median_rank, gap, p, cos_match, cos_other, cos_match_raw, cos_other_raw`; `layer` only for S3, empty
  otherwise)
- `results/<user>/core/vlm_gate.csv` — create (`lang, verdict, s1_top1, s2_top1, s3_best_top1, s3_best_layer,
  s4_english, en_s3_best_top1`; rows es, ru, ar)
- `results/<user>/core/vlm_stages.png` — create
- `results/<user>/embeddings/vlm_stages_qwen25_vl_3b.npz` — create (gitignored)

## Steps
- [ ] Write `src/vlm_stages.py`; the S0–S2 hook captures both tensors in one vision forward per batch.
- [ ] Tests (no model download; tiny random `Qwen2_5_VLConfig` vision tower, 2 images of 28x28):
      (1) pooled shapes `(2, 1280)` / `(2, 2048)` per tiny config widths; (2) pooling an image alone equals
      pooling it inside a batch of two (proves no cross-image mixing); (3) `check_window_slices` raises on a
      hand-made permutation that crosses images (negative case); (4) `stage_rows` on synthetic data where
      only stage S2 carries the concept gives top1 ≈ 1 at S2 and near chance at S0; (5) `cos_match -
      cos_other == gap` on random data; (6) `gate_verdict` returns each of the five verdicts on five
      hand-made row sets, one per row of ADR-QL14's table.
- [ ] `--smoke`, then the full run (7 languages x 50 word images + 1,000 photos through the vision tower).
- [ ] Add S3 rows (layers 0–36) and S4 rows from Q02's outputs; write the CSV and the figure (x: S0, S1,
      S2, S3 at layers 0/12/24/36 plus best, S4; one line per language; two panels: meaning, agreement).
- [ ] Open the figure with Read; run `verify-experiment`.
- [ ] Write `vlm_gate.csv` with `gate_verdict`; open it and check each verdict against the figure.
- [ ] In `## Notes`, write one line per language: the stage where its rank-1 first falls below English,
      the cosine pattern there (right pairs low, or wrong pairs high), and the verdict. End with the runs
      the gate allows Q09 to launch. This is what `.ledgers/qwen-lora-3-training/` Q09 reads.

## Definition of done
- `vlm_stages.csv` has S0, S1, S2, S3 (37 layers), S4 rows for all 7 languages and both pairs (S4 only for
  meaning), with the four cosine columns.
- `vlm_gate.csv` has a verdict for es, ru, ar; `## Notes` names the runs Q09 may launch.
- S3 rows equal the matching `vlm_layers.csv` rows from Q02 (same scorer, same states).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_stages && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
s = pd.read_csv(CORE_DIR / "vlm_stages.csv")
assert set(s.stage) == {"S0", "S1", "S2", "S3", "S4"}, set(s.stage)
assert set(s.lang.dropna()) == {"en", "es", "fr", "ru", "ar", "ja", "zh"}
l = pd.read_csv(CORE_DIR / "vlm_layers.csv")
l = l[(l.readout == "last") & (l.pair == "pixels_photo")][["lang", "layer", "top1"]]
m = s[(s.stage == "S3") & (s.pair == "pixels_photo")].merge(l, on=["lang", "layer"], suffixes=("", "_v"))
assert len(m) == 7 * 37 and (m.top1 - m.top1_v).abs().max() < 1e-9, "S3 must equal Part V"
assert {"cos_match", "cos_other", "cos_match_raw", "cos_other_raw"} <= set(s.columns)
assert ((s.cos_match - s.cos_other) - s.gap).abs().max() < 1e-6, "gap must equal cos_match - cos_other"
g = pd.read_csv(CORE_DIR / "vlm_gate.csv")
assert set(g.lang) == {"es", "ru", "ar"} and set(g.verdict) <= {"train-A", "train-B", "rethink", "drop", "none"}
print(s[s.stage.isin(["S0", "S1", "S2"]) & (s.pair == "pixels_photo")].pivot(index="lang", columns="stage", values="top1"))
print(g.to_string(index=False))
EOF
```

Expected: tests pass; the run finishes; a 7 x 3 table of rank-1 shares for S0, S1, S2; the gate table.

## Notes
