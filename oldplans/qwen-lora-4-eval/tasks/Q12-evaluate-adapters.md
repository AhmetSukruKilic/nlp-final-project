# Q12 — Evaluate every adapter, base vs fine-tuned tables
REPO: this · Depends: Q09, Q10 · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

This is the benchmark the owner asked for, on our own tests: the same Part V, V+3 and V+1 scripts run on
the six adapters, then one table per language comparing base, run A (LM) and run B (vision), averaged
over seeds with 95% intervals (ADR-QL08, ADR-QL10).

## Before / After

| | Today | After this task |
|---|---|---|
| "Did the fine-tune help Spanish?" | No answer | `ft_compare.csv` row: base vs lm vs vision, mean over 3 seeds, 95% interval, for each metric and language |
| Transfer and forgetting | — | Same table shows fr/ja (held out) and en/zh (untrained) |
| A figure | — | `ft_compare.png`: per language, base vs lm vs vision on the two headline metrics, with intervals |
| Per-adapter raw outputs | — | `vlm_layers_{tag}.csv`, `vlm_behaviour_summary_{tag}.csv`, `vlm_conflict_{tag}.csv` for the 6 tags |

**Unchanged on purpose:** the base outputs (untagged files), the scripts' scoring.

## Non-negotiables
- Metrics fixed now, before looking at any fine-tuned number:
  1. `pixels_photo_best`: rank-1 share, word image → photos, last-token read-out, at the base model's
     best layer for that language (layer chosen on base, then held fixed for every adapter);
  2. `pixels_photo_last`: same at layer 36;
  3. `english_from_pixels`: V+3 `correct_en`, route `pixels`, ask `english`;
  4. `read_from_pixels`: V+3 `correct`, route `pixels`, ask `read` (should stay near 1: a reading check);
  5. `photo_english`: V+3 `photo` route `correct_en` (language-free; forgetting check);
  6. `conflict_written` (en, zh only): V+1 `share_written`, condition `word`, last layer.
- Intervals: bootstrap over the 50 concepts (`src.compare.bootstrap_ci`, `N_BOOT`), pooling the three
  seeds per concept (mean of the seeds' hits per concept, then resample concepts). Also report the seed
  standard deviation.
- Difference vs base per metric with its own bootstrap interval (paired over concepts).
- Say nothing in this task about whether it "worked"; Q14 writes the interpretation.

## Context (anchors)
- `hpc/eval.lsf` (Q08) — `MODE`, `ADAPTER`, `TAG`.
- `scripts/run_vlm.py`, `run_conflict.py`, `run_behaviour.py` with `--adapter --tag` (Q10). Order per
  adapter: `run_vlm`, `run_conflict`, `run_behaviour` (behaviour reads the other two's states).
- `results/<user>/core/vlm_layers.csv`, `vlm_behaviour_summary.csv`, `vlm_conflict.csv` — base (Q02).
- `vlm_behaviour.csv` has per-concept rows (`word`, `correct`, `correct_en`) needed for paired intervals;
  `vlm_layers.csv` has only shares, so per-concept hits for metrics 1–2 must be recomputed from the saved
  npz states with `src.compare.correct_ranks` (centered as in Part V).
- `src/compare.py` — `bootstrap_ci`, `correct_ranks`, `similarity`.

## Files touched
- `src/ft_compare.py` — create (`per_concept_hits(states, layer)`, `pooled_ci`, `paired_diff_ci`, `table(...)`)
- `scripts/ft_compare.py` — create (reads base + 6 tags, writes `ft_compare.csv` and `ft_compare.png`)
- `tests/test_ft_compare.py` — create
- `results/<user>/core/ft_compare.csv`, `ft_compare.png` — create
- `results/<user>/core/vlm_layers_{tag}.csv`, `vlm_logit_lens_{tag}.csv`, `vlm_layers_{tag}.png`,
  `vlm_meta_{tag}.json`, `vlm_behaviour_{tag}.csv`, `vlm_behaviour_summary_{tag}.csv`,
  `vlm_behaviour_{tag}.png`, `vlm_conflict_{tag}.csv`, `vlm_conflict_{tag}.png`, `vlm_conflict_meta_{tag}.json`
  for tags `lm_seed{0,1,2}`, `vision_seed{0,1,2}` — create

## Steps
- [ ] Submit the 18 evaluation jobs (6 tags x 3 scripts, in order per tag) on HPC, or run on the Mac if
      HPC is busy (about 1.5 h per tag on the Mac); copy the CSV/PNG/JSON outputs back (npz states stay
      where they ran unless metrics 1–2 are computed there — then compute there and copy the CSV).
- [ ] Write `src/ft_compare.py`; tests: pooled interval contains the mean; paired difference of identical
      inputs is 0 with a zero-width interval; base best layer is chosen on base only (negative case: an
      adapter's own best layer is never used).
- [ ] Write `scripts/ft_compare.py`; run; open `ft_compare.png` with Read.
- [ ] Run `verify-experiment`. Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- `ft_compare.csv` has, for each of the 7 languages (6 metrics where defined), base, lm, vision values,
  intervals, seed SD and differences vs base.
- 60 tagged output files present and committed; no untagged base file changed.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.ft_compare && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
d = pd.read_csv(CORE_DIR / "ft_compare.csv")
assert set(d.lang.dropna()) >= {"en", "es", "fr", "ru", "ar", "ja", "zh"}
for tag in [f"{t}_seed{s}" for t in ("lm", "vision") for s in range(3)]:
    for f in (f"vlm_layers_{tag}.csv", f"vlm_behaviour_summary_{tag}.csv", f"vlm_conflict_{tag}.csv"):
        assert (CORE_DIR / f).exists(), f
print(d.head(20).to_string(index=False))
EOF
git diff --exit-code main -- "$(.venv/bin/python -c 'from src.config import CORE_DIR, ROOT; print((CORE_DIR / "vlm_conflict.csv").relative_to(ROOT))')" && echo "base conflict output unchanged"
```

Expected: tests pass; a table printed; `base conflict output unchanged`. (Base `vlm_layers.csv` and
`vlm_behaviour_summary.csv` legitimately differ from `main` if Q02 is not merged yet; compare with Q02's
committed version instead.)

## Notes
