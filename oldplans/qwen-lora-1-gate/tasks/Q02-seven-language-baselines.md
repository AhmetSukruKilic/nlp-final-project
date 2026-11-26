# Q02 — Part V and V+3 on seven languages, base baselines
REPO: this · Depends: — · Status: in_progress (code done, run pending on DTU HPC)
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

"Improved for other languages" needs a before. Part V and V+3 ran only English, Spanish, Russian,
Mandarin. This task runs the unchanged base model on all seven languages so French, Arabic and Japanese
get base numbers. Q10 later adds the adapter option to the same scripts.

## Before / After

| | Today | After this task |
|---|---|---|
| `vlm_layers.csv` | `lang` ∈ {en, es, ru, zh} | `lang` ∈ {en, es, fr, ru, ar, ja, zh} |
| `vlm_behaviour_summary.csv` | 4 languages x routes x asks | 7 languages x routes x asks |
| The en/es/ru/zh rows | today's numbers | identical numbers (same seed, same template) |
| `vlm_layers.png`, `vlm_behaviour.png` | 4 lines/bars | 7, each with its own colour, readable |

**Unchanged on purpose:** template, read-outs, `PAIRS` structure, logit-lens word ids (en and zh only),
`run_conflict.py` (stays en and zh), every number already published for en/es/ru/zh.

## Non-negotiables
- Do not change `src/vlm.py`, `layer_rows`, `ASK`, `N_PERM_LAYER`, or the 50-concept sample.
- If any en/es/ru/zh value differs from `main`, stop: that is a reproducibility bug, not a new result.
- Run the full jobs in the background (`run_in_background`) and wait for the notification; do not poll.

## Context (anchors)
- `scripts/run_vlm.py` — `LANGS = ("en", "es", "ru", "zh")` :32; `PAIRS` :34-37 built from `LANGS`;
  `COLORS` :38 has only en/es/ru/zh (plots will crash with a `KeyError` for fr/ar/ja); `plot_layers` :95,
  `plot_lens` :125 (lens panels are fixed to zh/en, keep them); `main` renders words with `render_words`.
- `scripts/run_behaviour.py` — `LANGS = ("en", "es", "ru", "zh")` :31; `plot` :47; loads
  `vlm_{VLM_KEY}.npz` :75 (needs `pixels_{lang}`/`text_{lang}` for every language, so run_vlm must run first).
- `scripts/build_site.py` :45-60 — reads `vlm_layers.csv` and groups by `lang`; check that the site still
  builds and the Part V section shows 7 languages (template may hard-code 4 colours).
- `src/config.py` — `LANG_NAMES`, `FONTS`, `FONT_SIZE` already cover all 7 languages.
- Existing outputs on `main`: `results/ahmetsukrukilic/core/vlm_layers.csv`, `vlm_behaviour_summary.csv`.

## Files touched
- `scripts/run_vlm.py` — edit (`LANGS`, `COLORS`)
- `scripts/run_behaviour.py` — edit (`LANGS`, plot colours/layout if needed)
- `scripts/build_site.py` — edit (only if the Part V or V+3 section breaks with 7 languages)
- `site/template.html` — edit (only if it hard-codes the 4 languages)
- `site/index.html` — regenerated
- `results/<user>/core/vlm_layers.csv`, `vlm_logit_lens.csv`, `vlm_layers.png`, `vlm_logit_lens.png`,
  `vlm_meta.json`, `vlm_behaviour.csv`, `vlm_behaviour_summary.csv`, `vlm_behaviour.png` — regenerated

## Steps
- [ ] Set `LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")` in both scripts (order as `LANG_NAMES`).
- [ ] Add colours for fr, ar, ja to `COLORS` in `run_vlm.py`; keep the four existing colours.
- [ ] `.venv/bin/python -m scripts.run_vlm --smoke`, then the full `run_vlm` in the background
      (about 1.75x the old run time).
- [ ] `.venv/bin/python -m scripts.run_behaviour --smoke`, then the full run in the background.
- [ ] Open `vlm_layers.png` and `vlm_behaviour.png` with Read: 7 languages, legend readable.
- [ ] `.venv/bin/python -m scripts.build_site`; open `site/index.html` sections for Part V and V+3.
- [ ] Run the `verify-experiment` skill.
- [ ] Record the new fr/ar/ja numbers (best-layer pixels→photo, V+3 english and read) in `## Notes`.

## Definition of done
- Both CSVs contain all 7 languages; en/es/ru/zh rows equal `main`'s to the last printed digit.
- Figures and site show 7 languages.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import io, subprocess, pandas as pd
from src.config import CORE_DIR, ROOT
for name, keys in (("vlm_layers.csv", ["readout", "pair", "lang", "layer"]),
                   ("vlm_behaviour_summary.csv", ["lang", "route", "ask"])):
    # The published 4-language numbers are Ahmet's (results/ahmetsukrukilic/); new runs land in CORE_DIR.
    rel = f"results/ahmetsukrukilic/core/{name}"
    old = pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"main:{rel}"], text=True)))
    new = pd.read_csv(CORE_DIR / name)
    assert set(new.lang.dropna()) >= {"en", "es", "fr", "ru", "ar", "ja", "zh"}, name
    m = old.merge(new, on=keys, suffixes=("_old", "_new"))
    assert len(m) == len(old), f"{name}: {len(old) - len(m)} old rows missing"
    col = "top1" if name == "vlm_layers.csv" else "correct"
    assert (m[f"{col}_old"] - m[f"{col}_new"]).abs().max() < 1e-9, f"{name}: old numbers changed"
    print(name, "ok:", len(old), "old rows identical,", len(new), "rows now")
EOF
```

Expected: tests pass, then two `ok:` lines.

## Notes

- 2026-11-25 (Uffe's session): code done, not run. `LANGS` is all 7 languages in `run_vlm.py` and
  `run_behaviour.py`; `COLORS` and the site's `--l-*` colours cover fr, ar, ja; the behaviour plot widens
  with the number of bars. The site's Part V section is data-driven (`meta.langs`), so no other template
  change; the logit-lens panels stay en/zh on purpose.
- The Mac has 17 GB of memory and Qwen in float32 needs about 15 GB, so the run moves to DTU HPC:
  `hpc/setup.sh` (one-time, login node) and `hpc/q02.lsf` (one A100 or 32 GB V100 job: run_vlm,
  run_conflict for its cache, run_behaviour). This pulls a small part of Q08 forward; Q08 extends `hpc/`.
- Verification fix: the old check read `main:results/<CORE_DIR user>/...`, but the published numbers are
  in `results/ahmetsukrukilic/`, and the run writes to `results/uffe0520/`. The check now reads
  Ahmet's files on `main`.
- Risk: the 4-language numbers were made on Apple MPS; CUDA float32 differs in the last bits. Shares of
  hits out of 50 should not move, but a near-tie can flip. If the check fails, compare the differing rows
  before calling it a bug.
- Next: copy back `results/uffe0520/core/vlm_*` from the cluster, run Verification, record fr/ar/ja numbers.

### Run record (HPClaude, 2026-11-26)

**No training.** Q02 is inference only: the unchanged base model, no fine-tuning, no adapters
(those start in `.ledgers/qwen-lora-3-training/`). Nothing below is a training run.

| | |
|---|---|
| Model | `Qwen/Qwen2.5-VL-3B-Instruct`, base weights, float32 (`src/vlm.py`), 37 layers incl. embeddings, width 2048, 64 image tokens per image |
| Data | 50 concepts (fixed sample, seed 0), 7 languages (en, es, fr, ru, ar, ja, zh), 20 photos per concept; inputs are rendered words ("pixels"), typed words ("text") and photos |
| Hardware | DTU HPC, LSF job 30369382, queue `gpua100`, host n-62-12-22, 1x NVIDIA A100-PCIE-40GB, 4 CPU cores, 12 GB RAM per core requested |
| Software | Python 3.11.9, torch 2.15.0+cu132 (CUDA 13.2), transformers 5.24.1, `HF_HUB_OFFLINE=1` |
| When | submitted 2026-11-25 15:17, started 15:30:02, finished 15:40:57 CET |
| Duration | 655 s wall (about 11 min), 1409 s including queue wait; peak host memory 11.2 GB |
| Script | `hpc/q02.lsf` unchanged, started by a 3-queue race wrapper (`~/q02_work/q02_race.lsf`, outside the repo) |
| Log | `hpc/logs/q02_30369382.out` / `.err` (on the cluster; `.err` has only weight-loading progress bars) |

Stages (each full run preceded by a `--smoke` run that writes nothing):

| Stage | Size | Time | Outputs in `results/uffe0520/core/` |
|---|---|---|---|
| `run_vlm` (Part V) | 1700 inputs, 1000 permutations | 160 s (hidden states 109 s) | `vlm_layers.*`, `vlm_logit_lens.*`, `vlm_meta.json` |
| `run_conflict` (V+1, cache for V+3) | 50 pairs, en and zh | 42 s | `vlm_conflict*`, `nearest/vlm_conflict_examples.png` |
| `run_behaviour` (V+3) | 1100 replies (50 x 22 route/ask/lang) | 210 s | `vlm_behaviour*` |

Reproducibility against `main` (Ahmet's MPS run): `vlm_behaviour_summary.csv` 13/13 en/es/ru/zh rows
identical; `vlm_layers.csv` 22 of 1036 rows differ by exactly 0.02 (one hit in 50, MPS vs CUDA near-ties),
which moves two best layers (ru pixels_photo last 36→32 at 0.50; ru text_photo mean 18→27, 0.86→0.88).
The Verification as written therefore fails; decision on tolerance pending with Uffe. Results committed
to `main` in 0240f10.
