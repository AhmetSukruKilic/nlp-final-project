# Z02 — D2 run: rank-1 share at every block
REPO: this · Depends: Z01 · Status: done (narrowed by ADR-ZL09)
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "D. Why it works" → D2 "Where in the network (Lecture 7)".

Run the Part I test (50 concepts, 7 languages, 1,000 photos) at every transformer block of the three
models: per block, the rank-1 share of word → photos per language and of word → English word (the
spelling-only score), so one can see at which block meaning appears and where form and meaning separate.
Z03 puts it on the results page and in `FINDINGS.md`.

## Before / After

| | Today | After this task |
|---|---|---|
| "At which block does a Spanish word image land on its photos?" | unanswerable; only the last block (`metrics.csv`) | `layers.csv`: one `top1` per model x block x pair with a 95% interval |
| Figure | none | `layers_<model>.png` for 3 models: word → photos (7 lines) and word → English word (6 lines) against block, chance line |
| Last block | `metrics.csv` centered `top1` | the same numbers, now also as `block == L` rows (built-in check) |

**Unchanged on purpose:** `metrics.csv`, `ranks.csv`, `site_data.json`, the `core_<model>.npz` caches,
`data/photos/manifest.json`, `scripts/run_core.py`, `src/vlm.py`.

## Non-negotiables
- Same inputs and scoring as Part I: words from `data/translations.tsv` via `load_translations`, rendered
  with `render_words`; photo vector = mean over the concept's 20 photos; centered cosine; candidates = 50.
- Embed photos per concept exactly as `run_core` does (`enc(p, every_block=True).mean(axis=0)` per concept,
  default batch size), so the last block reproduces `metrics.csv`.
- If any `block == L` `top1` differs from `metrics.csv` by more than 0.005, stop: that is a scoring bug,
  not a finding.
- Outputs only via `CORE_DIR` / `EMBEDDINGS_DIR`. Figures show no photos.
- Full runs in the background (DINOv3-H about 4 minutes extra per SPEC; three models about 15 minutes).

## Context (anchors)
- `SPEC.md` D2 paragraph (around line 251–258) and Output line (`layers.csv` (`model, block, pair, top1`),
  `layers_<model>.png`).
- `src/embed.py` — `Encoder.__call__(..., every_block=True)` from Z01 → `(N, L, D)`.
- `scripts/run_core.py` — `LANGS` :36, `PAIRS` :38, `load_photos(manifest)` :42 (import it, do not edit),
  words and labels :83–96, photo mean :125.
- `src/vlm.py` — `layer_rows(Q, C, n_perm, seed)` :49–70; returns 0-based `layer`; add 1 for `block`.
  Call it with `n_perm=0`: `src/compare.py` `permutation_pvalue` then returns 1.0 without shuffling, and
  `p` (with `gap`) is dropped from `layers.csv` — SPEC asks for `top1` only; the interval comes from
  `bootstrap_ci` inside `layer_rows`.
- `results/<user>/core/metrics.csv` — columns `model, pair, lang, against, variant, n, top1, ...`.
- `src/config.py` — `LANG_NAMES` :53, `N_BOOT` :65, `SEED` :66, `MODELS` :80.
- ADR-ZL01 (file names), PLAN.md "Data and output contract" (columns, 1-based `block`, cache layout).

## Files touched
- `src/layers.py` — create (`block_rows(model, E, pairs) -> list[dict]` wrapping `layer_rows` per pair;
  `check_last_block(rows, metrics) -> list[str]` returning mismatches; `plot_layers(model, df, path)`)
- `scripts/run_layers.py` — create (CLI `--models`, `--from-cache`; docstring with command and outputs)
- `tests/test_layers.py` — create
- `SPEC.md` — edit (D2 paragraph: one line naming `src/layers.py`, `scripts/run_layers.py`, 1-based
  blocks, extra `layers.csv` columns; ADR-ZL01)
- `results/<user>/core/layers.csv`, `layers_dinov3_h.png`, `layers_clip_b16.png`,
  `layers_untrained_vitb.png` — create
- `results/<user>/embeddings/layers_<model>.npz` — create (gitignored)

## Steps
- [ ] SPEC line first (fixed before seen), then `src/layers.py`: `block_rows` builds for each pair
      `Q = E[q]`, `C = E[c]` (`(50, L, D)`), calls `layer_rows(Q, C, n_perm=0)`, writes rows with columns
      `model, block, pair, top1, lang, against, n, ci_low, ci_high, median_rank` (block = layer + 1).
- [ ] `check_last_block(rows, metrics_df)`: for each model and pair, compare `block == L` `top1` with
      `metrics.csv` centered `top1`; return the mismatches over 0.005.
- [ ] `plot_layers`: two panels side by side, x = block, y = rank-1 share 0–1, one colour per language
      (own 7-colour map; English black), shaded interval, dotted chance line at 0.02.
- [ ] `scripts/run_layers.py`: load manifest, translations, photos (`load_photos`), render words; per model
      embed with `every_block=True`, save `layers_<model>.npz` (`words`, `photo`, one key per language);
      `--from-cache` reads it and checks `words`; write `layers.csv` (`float_format="%.4f"`) and the PNGs;
      run `check_last_block` against `metrics.csv` and exit non-zero on any mismatch; print the per-model
      block where `en_photo` first reaches its final value's interval.
- [ ] Tests (`tests/test_layers.py`, synthetic): `block_rows` on a planted signal that appears only from
      block 2 gives `top1` ≈ 0 at block 1 and 1.0 at block 2, `block` starts at 1, columns in contract
      order; `check_last_block` returns empty for matching numbers and one item for a 0.02 gap (negative
      case).
- [ ] Smoke: `--models untrained_vitb` (fast); then all three in the background.
- [ ] Open each `layers_<model>.png` with Read: labels readable, 7 + 6 lines, chance line.
- [ ] Run the `verify-experiment` skill (step 4 is the `metrics.csv` agreement), then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).
- [ ] Record in `## Notes`: per model, block of first `en_photo` above chance's interval and the final
      block value; same for `es_photo` and `es_en`.

## Definition of done
- `layers.csv` has 3 models x their blocks x 13 pairs = (32 + 12 + 12) x 13 = 728 rows.
- `block == L` rows equal `metrics.csv` centered `top1` to 2 decimals for every model and pair.
- Three figures exist; no photo in any of them.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
L = pd.read_csv(CORE_DIR / "layers.csv")
assert list(L.columns[:4]) == ["model", "block", "pair", "top1"], list(L.columns)
assert len(L) == (32 + 12 + 12) * 13, len(L)
assert L.groupby("model").block.agg(["min", "max"]).to_dict() == {
    "min": {"clip_b16": 1, "dinov3_h": 1, "untrained_vitb": 1}, "max": {"clip_b16": 12, "dinov3_h": 32, "untrained_vitb": 12}}
M = pd.read_csv(CORE_DIR / "metrics.csv").query("variant == 'centered'")[["model", "pair", "top1"]]
last = L[L.block == L.groupby("model").block.transform("max")]
m = last.merge(M, on=["model", "pair"], suffixes=("", "_core"))
assert len(m) == 3 * 13 and (m.top1 - m.top1_core).abs().max() <= 0.005, m[(m.top1 - m.top1_core).abs() > 0.005]
for k in ("dinov3_h", "clip_b16", "untrained_vitb"):
    assert (CORE_DIR / f"layers_{k}.png").exists(), k
print("layers ok:", len(L), "rows; last block matches metrics.csv")
EOF
```

Expected: tests pass, then `layers ok: 728 rows; last block matches metrics.csv`.

## Notes
2026-12-04 (Ahmet's Claude, for M005). **Scope narrowed by ADR-ZL09:** DINOv3-H and CLIP-B/16 only,
`<lang>_photo` pairs only, one figure `layers.png` (both models + Qwen's `last`/`pixels_photo` on relative
depth), plus `layers_onset.csv`. Not done (Backlog): `<lang>_en` rows, `untrained_vitb`, per-model PNGs.
The `## Verification` block above asserts 728 rows / 3 models / 13 pairs; it was run in the ADR-ZL09 form
(308 rows, 2 models, 7 pairs, same last-block assertion) and passed: `layers ok: 308 rows; last block
matches metrics.csv`. All 14 last-block `top1` equal `metrics.csv` exactly. `--from-cache` rerun gives
byte-identical CSVs. Run time on the Mac (MPS): a few minutes for DINOv3-H, 12 s for CLIP.

| model | lang | onset block (rel) | block at 0.5 | last block top1 [95% CI] |
|---|---|---|---|---|
| dinov3_h | en | 29 (0.91) | 31 | 0.70 [0.58, 0.82] |
| dinov3_h | es | 31 (0.97) | — | 0.42 [0.30, 0.56] |
| dinov3_h | ru | 30 (0.94) | — | 0.30 [0.18, 0.42] |
| clip_b16 | en | 12 (1.00) | 12 | 0.90 [0.82, 0.98] |
| clip_b16 | es | 12 (1.00) | — | 0.24 [0.12, 0.36] |
| clip_b16 | ru | — | — | 0.06 [0.00, 0.14] |
