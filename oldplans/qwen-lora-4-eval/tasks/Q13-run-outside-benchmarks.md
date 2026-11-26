# Q13 — Run the outside benchmarks
REPO: this · Depends: Q09, Q11 · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

This task runs the two benchmarks chosen in the "Outside benchmarks" ADR (written by Q11) on the base
model and the six adapters, so the gain (or its absence) is shown beyond our 50 words and English
forgetting is measured.

## Before / After

| | Today | After this task |
|---|---|---|
| Outside evidence | None | `ft_benchmarks.csv`: `benchmark, lang, model, seed, metric, score, n` for base + 6 adapters |
| Reproducing a score | — | `scripts/run_ft_benchmarks.py --benchmark NAME --adapter PATH --tag TAG` (thin wrapper around the harness command in the ADR) and `hpc/eval.lsf MODE=bench` |
| The base score | — | Compared with the published Qwen2.5-VL-3B score if the ADR lists one; difference noted |

**Unchanged on purpose:** our own evaluation scripts and their outputs; the benchmarks' official scoring
(use the harness, never re-implement a scorer).

## Non-negotiables
- Use exactly the benchmark versions, splits and commands in the "Outside benchmarks" ADR. A deviation is
  a new ADR first.
- Adapters are applied the same way as Q10 (load, merge, then evaluate) — reuse `src.vlm`/`src.ft_train`
  loading, or the harness's PEFT option if the ADR says so; record which.
- Base model first: if its score is far (more than 5 points) from the published one, stop and find why
  before running adapters.
- No benchmark images committed. Only the CSV and, if useful, a figure without images.

## Context (anchors)
- `.ledgers/qwen-lora/DECISIONS.md` — the "Outside benchmarks" ADR (Q11): names, commands, GPU estimate.
- `hpc/eval.lsf`, `hpc/README.md` (Q08).
- `results/<user>/adapters/{lm,vision}_seed{0,1,2}/` (Q09).
- `src/ft_train.py` — `load_adapter` (Q07).

## Files touched
- `scripts/run_ft_benchmarks.py` — create
- `hpc/eval.lsf` — edit (`MODE=bench` branch)
- `hpc/setup.sh` — edit (only if the harness needs installing)
- `requirements.txt` — edit (only if the harness is a pip package used outside HPC too)
- `results/<user>/core/ft_benchmarks.csv` — create
- `tests/test_run_ft_benchmarks.py` — create (argument parsing and CSV row shape only; no harness run)

## Steps
- [ ] Read the ADR; install the harness on HPC; run base on both benchmarks; compare with published.
- [ ] Write `scripts/run_ft_benchmarks.py` that runs one benchmark for one model and appends rows to
      `ft_benchmarks.csv` (idempotent: replaces rows with the same benchmark, model, seed).
- [ ] Submit 12 adapter jobs (6 adapters x 2 benchmarks); collect.
- [ ] Add per-language mean over seeds and seed SD to the printed summary (not a separate file).
- [ ] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- `ft_benchmarks.csv` has rows for base and all six adapters on both benchmarks, per language where the
  benchmark has languages.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
d = pd.read_csv(CORE_DIR / "ft_benchmarks.csv")
assert d.benchmark.nunique() == 2, d.benchmark.unique()
models = set(zip(d.model, d.seed.fillna(-1)))
assert len(models) == 7, models
print(d.groupby(["benchmark", "lang", "model"]).score.agg(["mean", "std", "count"]).to_string())
EOF
```

Expected: tests pass; a summary with 2 benchmarks and base + lm + vision (3 seeds each).

## Notes
