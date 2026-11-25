---
name: verify-data-hygiene
description: Check that a change in this repo commits no ImageNet photos or photo-derived images, no venv or cache, writes results only under results/<user>/, and leaves the shared inputs untouched. Use before every commit in this project, and whenever a script that writes files is added or changed.
allowed-tools: [Read, Bash, Grep, Glob]
---

# Verify data hygiene

Rules from HANDOVER.md ("Things that are easy to get wrong") and README.md ("Team rules"). ImageNet
photos must never be redistributed, and teammates must never get merge conflicts on results.

## Steps

1. List what would be committed: `git diff --cached --name-only` and `git status --porcelain`.
2. **No ImageNet pixels.** FAIL if any staged or untracked-and-not-ignored path matches
   `data/photos/*/`, `results/*/core/nearest/`, `results/*/core/generated/`, `.downloads/`, or is any
   `.png`/`.jpg` whose producing script puts photos into it. For a new image under `results/`, open the
   script that wrote it and check whether `load_photos` output reaches the figure. Contact sheets that
   contain photos belong in `results/*/core/nearest/` (gitignored), never beside the CSVs.
3. **Ignore rules hold.** `git check-ignore -v data/photos/x/00.png results/u/core/nearest/a.png results/u/core/generated/a.png`
   must print a rule for each.
4. **No environment files.** FAIL on `.venv` (a symlinked `.venv` is not matched by the `.venv/`
   pattern, so check it by name), `__pycache__`, `.pytest_cache`, `data/fonts/`, model weights,
   `*.npz` embeddings.
5. **Own results folder.** Every changed path under `results/` must be under
   `results/$(.venv/bin/python -c "from src.config import results_user; print(results_user())")/`.
   Files under another person's folder: FAIL unless the user asked for it.
6. **Shared inputs unchanged.** `git diff "$(git merge-base HEAD origin/main)" --stat -- data/paper_class_names.tsv data/photos/manifest.json`
   must be empty, and `git diff "$(git merge-base HEAD origin/main)" -- src/config.py | grep -E 'N_CONCEPTS|SAMPLE_SEED'` must print
   nothing. Changes here need team agreement: report them, do not commit.
7. **New scripts write to the right place.** For each new or changed file in `scripts/`, check that
   outputs go through `CORE_DIR`, `EMBEDDINGS_DIR` or `CORE_DIR / "nearest"` from `src/config.py`, not
   hard-coded paths.
8. Report `data hygiene: PASS` or `FAIL` with each offending path and the rule it breaks.
