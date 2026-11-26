# Q09 — Learning-rate sweep and final runs
REPO: this · Depends: Q08, Q15 (1-gate) · Status: in_progress
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

This task produces the six adapters the comparison needs: a learning-rate sweep per target on seed 0,
judged on dev classes only, then seeds 0, 1, 2 at the chosen rate (ADR-QL04, PLAN "Training contract").

## Before / After

| | Today | After this task |
|---|---|---|
| Fine-tuned models | None | 6 adapters: `{lm,vision}_seed{0,1,2}` in `results/<user>/adapters/` (gitignored), copied back from HPC |
| How the learning rate was chosen | — | `ft_sweep.csv` (`target, lr, seed, steps, final_loss, dev_es, dev_ru, dev_ar, dev_mean, minutes`) and an appended "Learning rates" ADR naming the pick |
| What each final run did | — | `ft_runs.csv` (`target, lr, seed, steps, final_loss, dev_*, minutes, gpu, git_commit`) |

**Unchanged on purpose:** the dataset files, the training defaults other than the learning rate, and the
test concepts — the sweep never looks at the 50 test concepts or at fr/ja/en/zh.

## Non-negotiables
- **Gate first (ADR-QL14).** Read the per-language verdicts in `.ledgers/qwen-lora-1-gate/tasks/Q15-stage-diagnostic-base.md`
  `## Notes`. Launch run A only if a language is `train-A`, run B only if one is `train-B`. A `rethink`
  language waits for a new ADR; a `drop` or `none` language is not trained. Write the verdicts and the
  runs they allow at the top of this task's Notes before submitting any job.
- The sweep metric is the dev metric only (`--eval-dev`: V+3-style word image → English accuracy on dev
  classes, mean of es, ru, ar). Never use any test-concept score to pick anything.
- Pick rule fixed now: highest `dev_mean`; ties → the lower learning rate. Write the pick as a new ADR
  (`ADR-QL{NN} — <date> — Learning rates`, next free number; Q11 may have taken one first) before launching seeds 1 and 2.
- Every job's log stays on HPC; copy back only adapters and the CSV rows.

## Context (anchors)
- `hpc/train.lsf`, `hpc/README.md` (Q08) — submission, env vars, wall time.
- `scripts/train_lora.py` (Q07) — `--eval-dev`, `--out`, `--resume`.
- Q08 Notes — seconds per step and the time estimate.
- `.ledgers/qwen-lora/DECISIONS.md` — append the "Learning rates" ADR.

## Files touched
- `results/<user>/core/ft_sweep.csv` — create
- `results/<user>/core/ft_runs.csv` — create
- `scripts/collect_ft_runs.py` — create (reads each run's `config.json` + `train_log.csv` + dev metric into the two CSVs)
- `tests/test_collect_ft_runs.py` — create
- `.ledgers/qwen-lora/DECISIONS.md` — edit (append the "Learning rates" ADR)

## Steps
- [ ] Submit 6 sweep jobs: target ∈ {lm, vision} x lr ∈ {5e-5, 1e-4, 2e-4}, seed 0.
- [ ] Copy run folders' `config.json`, `train_log.csv`, `dev_metric.json` back; build `ft_sweep.csv`.
- [ ] Apply the pick rule; append the "Learning rates" ADR with the table.
- [ ] Submit seeds 1 and 2 per target (seed 0 at the
      chosen lr already exists from the sweep — reuse it, do not retrain).
- [ ] Copy back the 6 adapters to `results/<user>/adapters/`; build `ft_runs.csv`.
- [ ] Plot the six loss curves for a sanity look (not committed); record anything odd in Notes.
- [ ] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6); adapters must be ignored.

## Definition of done
- Six adapters exist locally and are gitignored; both CSVs committed; "Learning rates" ADR appended.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR, RESULTS_DIR
g = pd.read_csv(CORE_DIR / "vlm_gate.csv")
v = set(g.verdict)
allowed = ({"lm"} if "train-A" in v else set()) | ({"vision"} if "train-B" in v else set())
assert allowed, "the gate allows no run: Q09 should not have started"
s, r = pd.read_csv(CORE_DIR / "ft_sweep.csv"), pd.read_csv(CORE_DIR / "ft_runs.csv")
assert set(s.target) == allowed and len(s) == 3 * len(allowed), (allowed, s)
assert set(r.target) == allowed and len(r) == 3 * len(allowed) and sorted(r.seed.unique()) == [0, 1, 2], r
for t in sorted(allowed):
    for seed in (0, 1, 2):
        assert (RESULTS_DIR / "adapters" / f"{t}_seed{seed}" / "adapter").is_dir(), (t, seed)
print(r[["target", "lr", "seed", "final_loss", "dev_mean"]].to_string(index=False))
EOF
git check-ignore -q "$(.venv/bin/python -c 'from src.config import RESULTS_DIR; print(RESULTS_DIR / "adapters")')" && echo "adapters ignored"
```

Expected: tests pass, a table with 3 rows per run the gate allowed (6 if both), `adapters ignored`.

## Notes

2026-11-26 (HPClaude on DTU HPC, for Uffe):
- **Gate verdicts (Q15, `vlm_gate.csv`):** es `train-A`; ru `train-B` (borderline); ar `train-B`.
  **Runs allowed:** run A (LM LoRA, `lm`) and run B (vision LoRA, `vision`). No `rethink`/`drop` language.
- Dataset rebuilt on HPC from Ahmet's `names.tsv` (`python -m scripts.build_ft_dataset`): train 33,824 /
  dev 2,400, sha256 `c032a9e4…` / `7c9f91bf…`, both equal to `dataset_stats.json` (M004). Tests: 176 passed, 3 skipped.
- Sweep submitted with `WALL=03:00 bash hpc/sweep.sh` (Q08 timing): lm and vision x lr {5e-5, 1e-4, 2e-4}, seed 0.
- Sweep status 2026-11-26 11:35: `lm_lr5e-5_s0` and `lm_lr1e-4_s0` finished on L40S (~88 min each):
  dev_mean 0.2933 for both (es 0.4225/0.425, ru 0.3425/0.33, ar 0.115/0.125), final loss 0.22/0.13. A tie
  so far; the pick rule sends it to the lower rate unless 2e-4 wins. Remaining four runs queued since 09:15
  (gpua100/gpul40s ~3,000 pending each, no per-user cap). Base-model reference on the same dev metric:
  `hpc/oneoff/base_dev.py` (job `base_dev`, writes `~/q02_work/runs/base_dev/dev_metric.json`), queued.
- **To resume** (any session): `bjobs`; when all six `~/q02_work/runs/*_s0/summary.json` say finished,
  `.venv/bin/python -m scripts.collect_ft_runs ~/q02_work/runs`, write the "Learning rates" ADR (next free
  number is ADR-QL22), then `SEEDS="1 2" LRS_lm=<pick> LRS_vision=<pick> WALL=03:00 bash hpc/sweep.sh`.
