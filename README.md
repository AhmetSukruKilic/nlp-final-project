# nlp-final-project

Do vision transformers read meaning or form? A small-scale reproduction of Gjølbye et al. (2026,
arXiv:2610.13252) with a Chinese-character extension. Plan: `SPEC.md`. Proposal: `CONTEXT.md`.
Current state and next steps: `HANDOVER.md`.

## Quickstart (fresh clone)

```bash
git checkout feature/reproduction-pipeline
bash scripts/setup.sh                    # venv, fonts, Unihan, backgrounds, model weights, tests
.venv/bin/python -m scripts.run_pilot    # all checks must PASS
bash scripts/run_chain.sh                # full run (several hours on Apple Silicon for DINOv3-H)
```

`setup.sh` downloads about 6 GB in total (Imagenette about 340 MB, model weights about 5.5 GB into
`~/.cache/huggingface`). Use `SKIP_MODELS=1` to skip the weight prefetch; models then download
on first use. DINOv3 is loaded from timm's ungated copies of Meta's weights (same DINOv3
license; do not redistribute the weights).

Single runs: `.venv/bin/python -m scripts.run_all --models dinov2_b clip_b16 --langs en`.
Models: `dinov2_b`, `clip_b16`, `untrained_vitb`, `dinov3_l`, `dinov3_h` (main), `dinov3_b`.

## Working as a team

- Everyone writes to their own folder, `results/<your git user.name>/` (lowercased). Override
  with `RESULTS_USER=name`. So pulls never conflict on results.
- Committed per person: `metrics/`, `figures/`, `pilot/`. Not committed: `embeddings/` (large),
  `logs/` (local paths).
- Inputs everyone shares and must not change: `data/vocab_*.json`,
  `data/backgrounds/manifest.json` (the exact Imagenette files; `setup.sh` warns on a mismatch).
- Branch rule: work on a feature branch, merge into `main` only through a PR.
