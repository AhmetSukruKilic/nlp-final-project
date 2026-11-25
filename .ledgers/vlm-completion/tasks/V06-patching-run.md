# V06 — V+2 activation patching run
REPO: this · Depends: V01, V05 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` V+2 Causal test (activation patching, :334-339), with the details V01 wrote from
ADR-VC05/06/07. Output `vlm_patching.csv` (`layer, lang, n, logit_diff_mean, flip_share` + extras).

Answers: if the word-image state of concept A at layer L is written into the photo run of concept B, does
the reply move from B's name to A's, and from which layer on? Write-up is V08.

## Before / After

| | Today | After this task |
|---|---|---|
| "Do the late layers where routes meet drive the answer?" | only correlational evidence (FINDINGS §7, §9) | `vlm_patching.csv`: per language and layer, share of photo runs whose next token flips to the written concept |
| Is a flip specific to A? | — | `condition = other` rows: same patch from a third concept, still scored toward A |
| Figure | — | `vlm_patching.png`: flip share by layer, one line per language, `word` solid, `other` dashed, 95% bands |

**Unchanged on purpose:** all existing results files and caches, `src/vlm.py`, `scripts/run_behaviour.py`
(its `ASK` is imported), `scripts/run_conflict.py`.

## Non-negotiables
- SPEC must already contain the V01 V+2 details (`grep -c "a third concept" SPEC.md` ≥ 1). If not, stop.
- Questions are `ASK["pixels", "english"]` and `ASK["photo", "english"]` imported from
  `scripts.run_behaviour`, not retyped.
- One Qwen job at a time on the Mac. The full run goes to the background; do not poll.
- No figure with photos is written outside `CORE_DIR / "nearest"` (this task writes none).

## Context (anchors)
- `src/patching.py` (V05) — `patch_last_token`, `margins`, `usable`, `patching_row`, `third_concept`.
- `src/vlm.py` — `VLM` :73, `_lm` :85, `_captured` :86, `_inputs` :102, `states` :109 (for the A states:
  `states(word_images, [ASK["pixels","english"]] * n)["last"]` → `(n, 37, 2048)`), `first_token_ids` :156.
- `scripts/run_behaviour.py` — `ASK` :34-39.
- `scripts/run_conflict.py` — `written = derangement(n, SEED)` :117, `pick` :118 (copy the expression; do not
  import `main`).
- `scripts/run_core.py` — `load_photos` :42.
- `src/render.py` — `render_words(labels, lang)` :32; `src/concepts.py` — `load_translations` :29.
- Clean and patched photo runs: one forward of `vlm.model(**vlm._inputs(images, slots))`, logits at
  `[:, -1]`; all photo prompts have the same length, so batches have no padding (assert
  `attention_mask.all()`, as `states` :129). Clear `vlm._captured` after every forward.

## Files touched
- `scripts/run_patching.py` — create
- `results/<user>/core/vlm_patching.csv` — create
- `results/<user>/core/vlm_patching.png` — create
- `results/<user>/core/vlm_patching_meta.json` — create (questions, pairs `written`, `third`, `pick`, ids per
  concept, excluded pairs and why, run time)

## Steps
- [ ] Docstring as `scripts/run_conflict.py` :1-11; flags `--smoke` (4 concepts, layers {0, 18, 30, 36},
      en only; prints the table; writes nothing) and default.
- [ ] Inputs: manifest words (English names), `labels[lang]` for en, es, ru, zh; `written`, `third =
      third_concept(written, SEED + 1)`, `pick`; one photo per concept; ids = `vlm.first_token_ids(word)`.
- [ ] Clean run: photo of B with the photo question → logits → clean margins (A = `written[i]`); `mask =
      usable(...)`. Same clean run serves every language and condition.
- [ ] Sources: per language, `states(word images of all 50 concepts, pixels question)["last"]`; the patch
      for row i is source[written[i]] (`word`) or source[third[i]] (`other`), at layer L.
- [ ] For each condition, language, L in 0..36: batched patched runs with `patch_last_token(vlm._lm.layers, L,
      vectors)` → patched margins → `patching_row` → row with `model, condition, lang, layer`.
- [ ] Write CSV (columns `model, condition, lang, layer, n, n_excluded, logit_diff_mean, flip_share, ci_low,
      ci_high`), meta JSON, figure. `--smoke` first; then the full run in the background (about 15,000
      forwards; Part V's 1,400 took about 8 minutes, so expect about 1.5 h).
- [ ] Open the figure with Read. Run `verify-experiment`, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).
- [ ] Notes: n per language, flip share at layers 12, 24, 28, 32, 36 for both conditions, run time.

## Definition of done
- `vlm_patching.csv` has 2 conditions x 4 languages x 37 layers = 296 rows; n identical across layers
  within a (condition, lang).
- The smoke run and the full run agree on the smoke cells (same seed, same pairs).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import json, pandas as pd
from src.config import CORE_DIR
d = pd.read_csv(CORE_DIR / "vlm_patching.csv")
for c in ["layer", "lang", "n", "logit_diff_mean", "flip_share", "condition", "ci_low", "ci_high", "n_excluded"]:
    assert c in d.columns, c
assert len(d) == 296 and set(d.condition) == {"word", "other"} and set(d.lang) == {"en", "es", "ru", "zh"}
assert sorted(set(d.layer)) == list(range(37))
assert (d.groupby(["condition", "lang"]).n.nunique() == 1).all() and ((d.n + d.n_excluded) == 50).all()
s = d.dropna(subset=["flip_share"])
assert s.flip_share.between(0, 1).all() and (s.ci_low <= s.flip_share + 1e-9).all() and (s.flip_share <= s.ci_high + 1e-9).all()
json.loads((CORE_DIR / "vlm_patching_meta.json").read_text())
assert (CORE_DIR / "vlm_patching.png").exists()
print("vlm_patching ok:", len(d), "rows; n per lang:", d[d.condition == "word"].groupby("lang").n.first().to_dict())
EOF
```

Expected: tests pass, then `vlm_patching ok: 296 rows; n per lang: {...}`.

## Notes
