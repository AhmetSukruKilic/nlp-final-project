# T04 — Colab notebook and `scripts/fetch_fonts.sh`
REPO: this · Depends: T03 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> i have access to colab

The owner runs all training on Colab Pro (ADR-TR12). This task writes the notebook that turns a fresh
Colab session into finished runs: clone, fonts, data, the run list, checkpoints and results on Drive, and
an optional push of the result files. Fonts are gitignored, so their download moves into a small script
both `setup.sh` and Colab call. T05 is the owner running it.

## Before / After

| | Today | After this task |
|---|---|---|
| Owner opens Colab | Nothing to run | Opens `notebooks/textrate_colab.ipynb` from GitHub, sets the GPU, runs all cells |
| Session dies mid-grid | n/a | Rerunning all cells skips finished runs (json present on Drive) and resumes the current one from its Drive checkpoint |
| Fonts on a fresh machine | Only via `scripts/setup.sh` (also builds a venv and fetches val photos) | `bash scripts/fetch_fonts.sh` fetches only the fonts; `setup.sh` calls it and behaves as before |
| Results back in the repo | n/a | Files in `MyDrive/textrate/results/runs/`; optional last cell commits them to `feature/text-rate` |

**Unchanged on purpose:** what `scripts/setup.sh` downloads and where; the training script's CLI.

## Non-negotiables
- The notebook never edits code; it only runs `python -m scripts.textrate_fetch` and
  `python -m scripts.textrate_train` with arguments.
- `RESULTS_USER=ahmetsukrukilic` is set before any script runs.
- The push cell only stages `results/ahmetsukrukilic/textrate/runs/*` by name pattern; it is off by default
  (`PUSH = False`) and reads `GH_TOKEN`, `GIT_NAME`, `GIT_EMAIL` from Colab secrets
  (`google.colab.userdata`). Commit message: `T05: text-rate runs <date>`. No AI attribution.
- No outputs saved in the committed notebook (clear outputs before commit).

## Context (anchors)
- `scripts/setup.sh` :15–27 — the font `fetch` lines and the `fetch` helper above them.
- REFERENCE.md "Commands", "Result files".
- ADR-TR04 (the 12 runs), TR10 (untrained first), TR12 (Drive layout).
- The repo is public: `https://github.com/AhmetSukruKilic/nlp-final-project.git`.

## Files touched
- `scripts/fetch_fonts.sh` — create (the `fetch` helper and font lines from `setup.sh`)
- `scripts/setup.sh` — edit (replace those lines with `bash scripts/fetch_fonts.sh`)
- `notebooks/textrate_colab.ipynb` — create
- `README.md` — edit (one line under Layout pointing to the notebook and the ledger)

## Steps
- [x] Move fonts into `scripts/fetch_fonts.sh` (idempotent: skip a file that exists). Make `setup.sh` call it.
- [x] Notebook cells: (1) `nvidia-smi`, mount Drive; (2) clone or pull `feature/text-rate` into
      `/content/nlp-final-project`, `pip install -q -r requirements.txt` minus torch (Colab has it);
      (3) `bash scripts/fetch_fonts.sh`; (4) `python -m scripts.textrate_fetch --out /content/textrate_data`
      unless both npz exist (about 20–30 min); (5) run list: `resnet18-untrained-s{0,1,2}` then
      `resnet18-sup-r{00,05,20,50}-s{0,1,2}` in that order, each with
      `--ckpt-dir /content/drive/MyDrive/textrate/ckpt --out /content/drive/MyDrive/textrate/results/runs`,
      skipping a run whose json exists; (6) copy the Drive results into the clone's
      `results/ahmetsukrukilic/textrate/runs/`; (7) optional push.
- [x] A `RUNS` variable at the top lets T06 and T07 add their runs without editing cell code.
- [x] Clear outputs; check the notebook is valid JSON with `python -m json.tool`.
- [x] README line.

## Definition of done
- `bash scripts/setup.sh` still fetches the same fonts (dry check: `bash scripts/fetch_fonts.sh` on the Mac
  reports all fonts present and downloads nothing).
- Notebook parses, has no outputs, and every shell command in it also runs on the Mac when the paths are
  swapped (checked by running cells 3–5 equivalents locally with smoke data and `--epochs 0`).

## Verification
```bash
bash scripts/fetch_fonts.sh && ls data/fonts | wc -l && \
.venv/bin/python -c "
import json; nb=json.load(open('notebooks/textrate_colab.ipynb'))
assert all(not c.get('outputs') for c in nb['cells']), 'outputs present'
src=''.join(''.join(c['source']) for c in nb['cells'])
for s in ['RESULTS_USER','textrate_fetch','textrate_train','fetch_fonts.sh','PUSH = False','drive.mount']: assert s in src, s
print('notebook ok', len(nb['cells']), 'cells')" && \
RESULTS_USER=smoke .venv/bin/python -m scripts.textrate_train --data .downloads/textrate_smoke --seed 1 --epochs 0 \
  --out .downloads/textrate_smoke/runs && ls .downloads/textrate_smoke/runs/resnet18-untrained-s1.json
```
Expected: font count unchanged (13), `notebook ok N cells`, and the json path printed.

## Notes
2026-12-22, done.

- **Verification:** passed as written: `fetch_fonts.sh` reported 13 files and downloaded nothing, `notebook ok
  9 cells`, `resnet18-untrained-s1.json` written. `bash -n scripts/setup.sh` clean.
- **Fonts:** `fetch_fonts.sh` holds the same 10 `fetch` lines as `setup.sh` had. The Mac has 13 because
  `ArefRuqaa-Regular.ttf`, `NotoNaskhArabic-Regular.ttf`, `NotoSansArabic-Bold.ttf` came from elsewhere (no
  script fetches them); a fresh Colab gets 10. Text-rate needs only NotoSans Regular/Bold, NotoSerif, Caveat.
- **Notebook layout (9 cells):** intro; settings (`RESULTS_USER`, paths, `PUSH = False`, `RUNS`, `run_id`,
  `sh` helper that streams output and raises on a non-zero exit); then cells 1–7 as in Steps. `RUNS` entries
  are dicts `arch, train, rate, seed` (`train="untrained"` means `--epochs 0`) plus optional `extra` CLI
  args, so T06/T07 append entries, e.g. `dict(arch="vit_s", train="untrained", seed=0)`. Runs skip on the
  notebook side when the Drive json exists (the script would skip too, but only after loading data).
- **Local check of the cells:** executed the settings cell and cells 3–5 from the notebook JSON with paths
  swapped to `.downloads/textrate_smoke`: fonts ok, data skipped (npz present), `resnet18-untrained-s2`
  written, rerun skipped it. Also a `sup r50` run with `extra=["--epochs", 1]` (sup branch of the command),
  cell 6 copy into a scratch clone, cell 7 with `PUSH = False`. Scratch outputs deleted. Cells 1, 2 and the
  push path need Colab; not run.
- **Push cell:** stages `results/ahmetsukrukilic/textrate/runs/*` (git pathspec), commits only if something
  is staged, then `pull --rebase` and `push` to a token URL; the token is never written to git config and is
  masked in printed output.
- **Before T05:** `feature/text-rate` exists only locally (no `origin/feature/text-rate`). Colab clones from
  GitHub, so the branch must be pushed first.
- **Follow-up 2026-12-23 (owner asked for parallel sessions):** runs took about 49 min each on Colab, not
  20–30. `scripts/textrate_notebooks.py` now writes all notebooks: `textrate_colab.ipynb` (all runs,
  `SHARD = None`) and `textrate_colab_A/B/C.ipynb`, the same cells with `SHARD = "A"/"B"/"C"`, which filters
  `RUNS` to a disjoint part: A = untrained + rate 0 + rate 5, B = rate 20, C = rate 50 (ResNet-18 sup only;
  T06/T07 runs belong to no part, so they run with `SHARD = None`). Checked: parts disjoint, union = the 15
  runs, verification checks pass on all four. Edit the script, not the notebooks.
- **Follow-up 2026-12-23 (ADR-TR18):** settings cell has `ELSEWHERE = {"resnet18-sup-r20-s0"}`, removed from
  `RUNS` in every notebook (trained on the Mac). Part B = r20-s1, s2. Checked: parts disjoint, union = the 14
  Colab runs, r20-s0 in none.
- **Follow-up 2026-12-23 (ADR-TR19):** `textrate_colab_A/B/C.ipynb` deleted; `SHARD` and `ELSEWHERE` gone.
  One notebook: a run is done when its json is on Drive or in the clone's `results/ahmetsukrukilic/textrate/runs/`;
  the rest train `PARALLEL = 4` at a time (threads, one subprocess each, output lines prefixed with the run id,
  `--workers cpu_count // runs at once`); a failed run does not stop the others, the cell raises at the end.
  Checked on the Mac with training stubbed: 11 done skipped, 4 to train (r05-s2, r20-s1, r20-s2, r50-s2),
  started together.
- **Follow-up 2026-12-23 (first Colab try of ADR-TR19):** a 2-CPU runtime killed all 4 runs at once (exit
  code -9, out of RAM: each run holds the 2.6 GB train array). The run cell now caps runs at once by free RAM
  (`RAM_PER_RUN_GB = 6`, psutil) and warns when there are 4 CPUs or fewer.
- **Follow-up 2026-12-23 (last 4 runs, a1e4edd):** Colab T4 runtime (H100 not available), 48 CPUs, 187 GB:
  4 at once, 12 workers each, 3–8 s per epoch (earlier Colab runs about 49 s; data loading on the CPU is
  the limit, not the GPU). `r05-s2` resumed after epoch 31, `r50-s2` after 34, `r20-s2` from scratch.
  `r20-s1`'s epoch-2 checkpoint had an empty GradScaler state (saved without CUDA fp16), so resume failed;
  the checkpoint was deleted and `r20-s1` retrained from epoch 1 on CUDA. All 15 runs in the repo; the json
  `device` is `cuda` for these four but the GPU model (T4 vs others) is not recorded.
