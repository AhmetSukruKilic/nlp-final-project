# T05 — Untrained baseline, 12-run grid, summary, gate
REPO: this · Depends: T04 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> okay so i mean we can test that assumption by training vit we will check whether it sees dog or not dog then once we see it understands we gonna test it with dog text

> do both we might first need to check as baseline before training too

The main result. The owner runs the notebook on Colab (3 untrained + 12 trained runs). This session writes
the summary script, checks the runs arrived complete, computes the trend and decides the gate (ADR-TR11). Since ADR-TR17 the gate
unlocks nothing (T06, T07 retired): it is the pre-registered test of the main result.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does word reading rise with text rate?" | No data | `textrate_metrics.csv`: English, Russian and scrambled-English rank-1 per run and per rate (mean over seeds, class-bootstrap 95% interval), split by seen/unseen font, plus photo accuracy and head accuracy |
| The floor | Unknown | Untrained ResNet-18 rows (3 seeds) in the same table |
| Does the main test pass (ADR-TR11, ADR-TR17)? | Undecided | `textrate_gate.csv` with both conditions of ADR-TR11, their values and `pass` True/False; STATE.md updated |
| A picture | none | `textrate_trend.png`: rank-1 vs rate, English, Russian and scrambled English, seen and unseen fonts, untrained and chance lines |

**Unchanged on purpose:** the run files from Colab (read, never rewritten); hyperparameters (ADR-TR13).

## Non-negotiables
- Do not start until all 15 json files are present; a missing or partial run is a blocker, not something
  to average around.
- Gate computed exactly as ADR-TR11, before reading any other number in the table into the narrative.
- Intervals over the 10 classes (ADR-TR09), not over word images.
- If any 0% run has photo_acc < 0.60, stop: ADR-TR13 applies (new ADR, owner reruns), do not summarise.

## Context (anchors)
- REFERENCE.md "Result files" — CSV and json layout.
- `src/compare.py` `bootstrap_ci` :45; `src/config.py` `N_BOOT` :65, `SEED` :66, `TEXTRATE_DIR`.
- `src/textrate.py` `translit_ru`; `src/spelling.py` `spelling_similarity` :24; `scripts/run_core.py` `COGNATE` :39.
- `scripts/run_core.py` `plot_heatmaps` :60 — plot style (Agg backend).
- ADR-TR09, TR11, TR13.

## Files touched
- `scripts/textrate_summary.py` — create
- `tests/test_textrate_summary.py` — create
- `results/ahmetsukrukilic/textrate/runs/*.csv`, `*.json` — add (from Colab, 15 runs × 2 files)
- `results/ahmetsukrukilic/textrate/textrate_metrics.csv`, `textrate_gate.csv`, `textrate_trend.png` — create

## Steps
- [x] Owner step (blocker until done): run the notebook; get the 15 runs into
      `results/ahmetsukrukilic/textrate/runs/` (pull the push, or copy from Drive).
- [x] `textrate_summary.py`: load all runs; check each CSV has 360 rows and its json `epochs` matches the
      plan (0 or 60); per run and per (lang, font_seen) rank-1; per rate mean over seeds with the class
      bootstrap; Russian look-alike split (translit + `COGNATE`); head accuracy; photo accuracy.
- [x] Gate: condition (a) per seed r50 > r00 on English; condition (b) bootstrap interval of per-class
      (r50 − r00) pooled over seeds excludes 0. Write `textrate_gate.csv` (`condition, value, ci_low,
      ci_high, pass`) and a final row `gate, , , , True/False`.
- [x] Plot.
- [x] Tests (named): `test_gate_passes_on_rising_synthetic`, `test_gate_fails_on_flat_synthetic` (negative case),
      `test_bootstrap_over_classes_not_images` (10 values passed to bootstrap_ci),
      `test_incomplete_run_raises` (CSV with 359 rows → error).
- [x] Update STATE.md with the gate verdict (T06 and T07 are retired, ADR-TR17: nothing to unblock).

## Definition of done
- 15 runs committed (text only), three summary files committed.
- Gate verdict written in STATE.md and in this file's Notes, with the numbers.
- Notes hold the English, Russian and scrambled-English rank-1 per rate (mean and interval) copied from the CSV.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate_summary.py && \
ls results/ahmetsukrukilic/textrate/runs/*.json | wc -l && \
.venv/bin/python -m scripts.textrate_summary && \
cat results/ahmetsukrukilic/textrate/textrate_gate.csv
```
Expected: tests pass; `15`; gate CSV printed with a final `gate` row.

## Notes
- **Done 2026-12-23.** `scripts/textrate_summary.py`, `tests/test_textrate_summary.py` (5 tests: the 4 named
  plus `test_missing_run_raises`). Verification: 5 passed, `15`, gate CSV with final `gate,,,,True`.
- **Runs:** 15 present, 360 rows each, epochs 0/60 as planned; photo_acc of the 0% runs 0.898, 0.91, 0.90
  (all trained runs 0.872–0.91). Where they trained: T04 Notes (r20-s0 Mac fp32; r05-s2, r20-s1, r20-s2,
  r50-s2 on a Colab T4; the rest Colab A100/L4, GPU model not recorded).
- **Gate (ADR-TR11), decided first: PASS.** (a) English r50 − r00 per seed: s0 +0.742, s1 +0.800,
  s2 +0.725, all > 0. (b) per-class difference pooled over seeds +0.756, 95% class-bootstrap [0.586, 0.867],
  excludes 0. Since ADR-TR17 this unlocks nothing; it is the main pre-registered result.
- **Russian look-alikes (ADR-TR07), real split = the expected five:** accordion, bikini, leopard, pelican,
  scorpion (translit + spelling ≥ 0.5).
- **Rank-1 per rate, all 4 fonts, mean of 3 seeds [95% class-bootstrap]** (chance 0.10; untrained: en 0.172
  [0.047, 0.328], ru 0.097 [0.053, 0.142], en_scr 0.211 [0.061, 0.383]):

  | rate | English | Russian | scrambled English | head acc (en) | photo acc |
  |---|---|---|---|---|---|
  | 0% | 0.128 [0.011, 0.317] | 0.111 [0.017, 0.275] | 0.103 [0.011, 0.244] | 0.092 | 0.903 |
  | 5% | 0.200 [0.081, 0.389] | 0.128 [0.019, 0.292] | 0.167 [0.053, 0.342] | 0.119 | 0.904 |
  | 20% | 0.733 [0.647, 0.814] | 0.292 [0.128, 0.461] | 0.392 [0.300, 0.481] | 0.639 | 0.905 |
  | 50% | 0.883 [0.850, 0.919] | 0.319 [0.158, 0.489] | 0.369 [0.189, 0.567] | 0.800 | 0.885 |

- **Seen vs unseen fonts, English:** 20%: 0.928 vs 0.539; 50%: 1.000 vs 0.767 [0.700, 0.839].
- **Russian split at 50%:** look-alikes 0.561 [0.444, 0.639], other five 0.078 [0.000, 0.167] (near chance
  at every rate: 0.033, 0.056, 0.128, 0.078). The Russian rise is carried by words that spell like English.
- **Descriptive, not gated:** scrambled English rises to about 0.37–0.39 at 20–50% (letter shapes without
  the word carry part of it); English stays far above it. Photo accuracy drops about 2 points at 50%.
- Per-run English: r20 seeds 0.817 / 0.767 / 0.617 (most seed spread); r50 all three 0.883.

