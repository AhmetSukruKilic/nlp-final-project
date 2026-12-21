# T04 — Colab notebook and `scripts/fetch_fonts.sh`
REPO: this · Depends: T03 · Status: todo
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
- [ ] Move fonts into `scripts/fetch_fonts.sh` (idempotent: skip a file that exists). Make `setup.sh` call it.
- [ ] Notebook cells: (1) `nvidia-smi`, mount Drive; (2) clone or pull `feature/text-rate` into
      `/content/nlp-final-project`, `pip install -q -r requirements.txt` minus torch (Colab has it);
      (3) `bash scripts/fetch_fonts.sh`; (4) `python -m scripts.textrate_fetch --out /content/textrate_data`
      unless both npz exist (about 20–30 min); (5) run list: `resnet18-untrained-s{0,1,2}` then
      `resnet18-sup-r{00,05,20,50}-s{0,1,2}` in that order, each with
      `--ckpt-dir /content/drive/MyDrive/textrate/ckpt --out /content/drive/MyDrive/textrate/results/runs`,
      skipping a run whose json exists; (6) copy the Drive results into the clone's
      `results/ahmetsukrukilic/textrate/runs/`; (7) optional push.
- [ ] A `RUNS` variable at the top lets T06 and T07 add their runs without editing cell code.
- [ ] Clear outputs; check the notebook is valid JSON with `python -m json.tool`.
- [ ] README line.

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
