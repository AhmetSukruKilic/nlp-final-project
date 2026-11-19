# Handover

Date: 2026-11-19
Branch: `feature/reproduction-pipeline` (never commit to `main`, merge from branches only)
Plan: see `SPEC.md` (the authority) and `CONTEXT.md` (original proposal and instructor feedback).

The project reproduces the real protocol of Gjolbye et al. 2026 (arXiv:2610.13252) at small scale
(word image minus phase-randomized control, centered directions, top-10 retrieval and purity),
with DINOv2-base vs CLIP ViT-B/16, then extends it to Chinese characters with a partial Spearman
control for visual similarity. Note: the paper does NOT use WordSim-353, Spearman or analogies.

Work was stopped mid-build on request. Nothing below has been run yet, including the tests.

## Done (written, not yet executed)
- [x] `SPEC.md` written (by an Opus planning pass)
- [x] `src/config.py`, `src/vocab.py`, `data/vocab_en.json` (265 words), `data/vocab_zh.json` (117 chars)
- [x] `src/render.py`, `src/backgrounds.py`, `src/embed.py`, `src/evaluate.py`
- [x] `src/chinese_visual_control.py`, `src/plots.py`
- [x] `scripts/prepare_backgrounds.py`, `scripts/run_pilot.py`, `scripts/run_all.py`
- [x] `tests/test_render.py`, `tests/test_evaluate.py`

## Known bugs to fix first
- [ ] `src/config.py` `ModelSpec` has no `dim` field, but `src/embed.py` uses `spec.dim`. Add `dim: int = 768` (or per model).
- [ ] `scripts/run_pilot.py` seeds with `hash(w)`, which is salted per process. Use `zlib.crc32` instead.
- [ ] `src/chinese_visual_control.py` `run_visual_control` builds the font path from `unihan_path`, which breaks when it is None (en run). Use `config.FONTS` instead.
- [ ] `run_visual_control` permutation loop is slow (about 56 combos x 1000 perms). Lower `n_perm` for non-headline rows if needed.
- [ ] `tests/test_evaluate.py` imports `partial_spearman` from `src.chinese_visual_control`; confirm the import works.

## Environment state (not committed, recreate if missing)
- [ ] `.venv` was created and `pip install -r requirements.txt` was still running (torch is large). Check it finished, else rerun.
- [ ] Fonts in `data/fonts/` (gitignored): NotoSans, NotoSerif, NotoSansSC, NotoSerifSC from `github.com/google/fonts` (OFL). Two CJK downloads were still in progress and may be partial or truncated. Verify each loads with `PIL.ImageFont.truetype`, re-download if not. `config.py` expects `.otf` names for the SC fonts.
- [ ] Imagenette: `/tmp/imagenette2-320.tgz` was downloading (approved by the user). Check with `gzip -t`, extract, then run `scripts/prepare_backgrounds.py --source imagenette --imagenette-dir <extracted>/imagenette2-320/val`. Fallback: `--source procedural`.
- [ ] Optional: Unihan `Unihan_IRGSources.txt` into `data/unihan/` for the same-radical control (skip is allowed, see SPEC section 6.7).

## Next steps (SPEC section 10 build order)
- [ ] Fix the bugs above, then `pytest -q`
- [ ] Prepare backgrounds, inspect `results/pilot/backgrounds_sheet.png` for visible text
- [ ] Run `scripts/run_pilot.py`; all checks must PASS before anything else
- [ ] `scripts/run_all.py --langs en` for both models; sanity gate: CLIP beats chance (p < 0.05) on country_capital and one category
- [ ] `scripts/run_all.py --langs zh`, then read `results/metrics/visual_control_*.json`
- [ ] Plots, then optional DINOv3 and cross-lingual stretch (SPEC 6.9)
- [ ] Write the report; state the cut corners from SPEC section 11 honestly
- [ ] Open a PR from this branch into `main` (ask the user first)

## Working rules from the user
- Always work on a branch; merge to `main` only from branches.
- Pushes must look manual: no Claude attribution lines in commit messages or PRs.
- Keep token spend modest; plan in Opus, execute in Sonnet. Write a new handover if the budget gets near 90% used.
- Keep files local (not in OneDrive). No em dashes or en dashes in any output.
