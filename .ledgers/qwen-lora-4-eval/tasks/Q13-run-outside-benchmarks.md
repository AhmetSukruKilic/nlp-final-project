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
2026-11-26, prep only (Uffe's cloud Claude, M001/M002). No benchmark run, no install on HPC. Status stays
`todo`. Read from VLMEvalKit `main` on GitHub on 2026-11-26 (`run.py`, `vlmeval/config.py`,
`vlmeval/dataset/image_vqa.py`, `image_mcq.py`, `vlmeval/smp/file.py`); pin the commit you install.

**Setup on DTU HPC (separate venv, so this repo's pins stay untouched):**

```bash
git clone https://github.com/open-compass/VLMEvalKit.git ~/q13_work/VLMEvalKit
cd ~/q13_work/VLMEvalKit && git rev-parse HEAD     # record this commit in ft_benchmarks meta
python -m venv ~/q13_work/venv && ~/q13_work/venv/bin/pip install -e .
export LMUData=~/q13_work/LMUData                 # where VLMEvalKit puts the benchmark TSVs
```

- Data: `MTVQA_TEST.tsv` and `MMStar.tsv` download from `opencompass.openxlab.space` on first use
  (md5 checked by VLMEvalKit). If that host is blocked on the compute nodes, download on a login node
  first: the first `run.py` call with `--mode infer` on a tiny GPU job also fetches them.
- Model key `Qwen2.5-VL-3B-Instruct` exists in `vlmeval/config.py` (`Qwen2VLChat`,
  `min_pixels=1280*28*28`, `max_pixels=16384*28*28`, `use_custom_prompt=False`). Keep those pixel limits
  for base and adapters alike.

**Base model (run first; ADR-QL18 open item (a) before adapters):**

```bash
python run.py --data MTVQA_TEST MMStar --model Qwen2.5-VL-3B-Instruct --judge exact_matching --work-dir <WORK>/base --verbose
```

- MTVQA scoring needs no judge: `MTVQADataset.evaluate` is a substring match (answer lower-cased, dots
  removed, inside the lower-cased reply), x 100 per category and `Average`. Output
  `<work>/..._acc.json`.
- MMStar is a multiple-choice set (`ImageMCQDataset`); its `evaluate` falls back to `exact_matching`
  when no judge model is set. Passing `--judge exact_matching` makes that explicit, so no paid API judge
  is called (ADR-QL18 open item (d)). Check the run log says exact matching before trusting the score.

**Adapters (Q09 outputs):** VLMEvalKit loads a model folder, not a PEFT adapter. Export each adapter as a
merged checkpoint with the same merge as Q10, then point a config entry at it:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from src.vlm import VLM_ID, merge_adapter
model = merge_adapter(AutoModelForImageTextToText.from_pretrained(VLM_ID, dtype="bfloat16"), ADAPTER)
model.save_pretrained(OUT); AutoProcessor.from_pretrained(VLM_ID).save_pretrained(OUT)
```

Then in `vlmeval/config.py` (local edit, not committed anywhere) add one entry per adapter, a copy of
`Qwen2.5-VL-3B-Instruct` with `model_path=OUT`, named e.g. `Qwen2.5-VL-3B-lm_seed0`. About 7.5 GB per
merged checkpoint; delete after scoring (home quota is 30 GB, see 1-gate Q02 notes).

Still open for Q13 itself: (b) MMStar licence on its dataset card, (c) MTVQA per-language counts from
the TSV (`category` column), `scripts/run_ft_benchmarks.py` and `hpc/eval.lsf MODE=bench`.
