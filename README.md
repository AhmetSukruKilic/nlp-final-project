# nlp-final-project

Does a vision model put the written word "tiger", the same word in six other languages, and photos of
tigers close together? A bare-bones test built on Gjølbye et al. (2026, arXiv:2610.13252, Table 2), on a random sample
of the paper's 200 class names. Findings: `FINDINGS.md`. Method and the plan for the next phase: `SPEC.md`. State and next steps: `HANDOVER.md`.

## Quickstart

```bash
bash scripts/setup.sh                    # venv, fonts, 1,000 ImageNet photos (about 700 MB download), tests
.venv/bin/python -m scripts.run_core     # 3 models; about 3 minutes on Apple Silicon
```

Results go to `results/<your git user.name>/core/` (override with `RESULTS_USER=name`): `metrics.csv`,
`ranks.csv`, one heatmap per model, `words.png`.

Interactive results page: open `site/index.html` in a browser. Rebuild it after a new run with
`.venv/bin/python -m scripts.build_site`.

## Layout

- `data/paper_class_names.tsv`: the paper's 200 class names. `src/concepts.py` samples `N_CONCEPTS` of them
  (`src/config.py`; rerun `scripts/fetch_photos.py` after changing it).
- `data/translations.tsv`: each sampled name in Spanish, French, Russian, Arabic, Japanese, Mandarin.
- `src/render.py` word images, `src/embed.py` models, `src/compare.py` similarity and statistics.
- `scripts/fetch_photos.py`, `scripts/run_core.py`, `scripts/seed_check.py` (same test on other random samples),
  `scripts/nearest_photos.py` (nearest single photos per word), `scripts/generate.py` (draw pictures from
  word embeddings with a diffusion decoder; about 7 GB of downloads, 11 s per picture).
- `notebooks/textrate_colab.ipynb`: Colab driver for the text-rate experiment (train small models on photos with
  words pasted in); tasks and decisions in `.ledgers/text-rate/`. `scripts/fetch_fonts.sh` fetches only the fonts.
- `legacy/`: only the frozen renderer (`legacy/src`) and photo backgrounds that `scripts/paper_protocol.py`
  loads for the paper's own word-vector method. The full earlier pipeline is on `feature/reproduction-pipeline`.

## Team rules

- Everyone writes to their own `results/<name>/` folder, so pulls never conflict on results.
- Shared inputs, do not change without agreement: `data/paper_class_names.tsv`, `data/photos/manifest.json`,
  and `N_CONCEPTS` / `SAMPLE_SEED` in `src/config.py`.
- Work on a feature branch, merge into `main` only through a PR.
