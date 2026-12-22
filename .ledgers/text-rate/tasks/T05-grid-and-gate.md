# T05 — Untrained baseline, 12-run grid, summary, gate
REPO: this · Depends: T04 · Status: todo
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
- [ ] Owner step (blocker until done): run the notebook; get the 15 runs into
      `results/ahmetsukrukilic/textrate/runs/` (pull the push, or copy from Drive).
- [ ] `textrate_summary.py`: load all runs; check each CSV has 360 rows and its json `epochs` matches the
      plan (0 or 60); per run and per (lang, font_seen) rank-1; per rate mean over seeds with the class
      bootstrap; Russian look-alike split (translit + `COGNATE`); head accuracy; photo accuracy.
- [ ] Gate: condition (a) per seed r50 > r00 on English; condition (b) bootstrap interval of per-class
      (r50 − r00) pooled over seeds excludes 0. Write `textrate_gate.csv` (`condition, value, ci_low,
      ci_high, pass`) and a final row `gate, , , , True/False`.
- [ ] Plot.
- [ ] Tests (named): `test_gate_passes_on_rising_synthetic`, `test_gate_fails_on_flat_synthetic` (negative case),
      `test_bootstrap_over_classes_not_images` (10 values passed to bootstrap_ci),
      `test_incomplete_run_raises` (CSV with 359 rows → error).
- [ ] Update STATE.md with the gate verdict (T06 and T07 are retired, ADR-TR17: nothing to unblock).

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
