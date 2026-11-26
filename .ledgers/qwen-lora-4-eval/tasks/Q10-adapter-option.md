# Q10 — Adapter option in the evaluation scripts
REPO: this · Depends: Q02, Q07 · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

Base and fine-tuned models must be scored by the same scripts (invariant, ADR-QL08). This task lets
`run_vlm`, `run_behaviour` and `run_conflict` load a LoRA adapter and write tagged outputs, without changing
anything they do when no adapter is given. Q12 uses it on the six adapters.

## Before / After

| | Today | After this task |
|---|---|---|
| `python -m scripts.run_vlm` | base model → `vlm_layers.csv` … | identical bytes |
| `python -m scripts.run_vlm --adapter A --tag lm_seed0` | flag unknown | base + adapter merged → `vlm_layers_lm_seed0.csv`, `vlm_logit_lens_lm_seed0.csv`, `vlm_layers_lm_seed0.png`, `vlm_meta_lm_seed0.json`, states `vlm_qwen25_vl_3b_lm_seed0.npz` |
| Same for `run_behaviour`, `run_conflict` | — | tagged outputs; `run_behaviour --tag T` reads the tagged npz files |
| `--adapter` without `--tag` | — | error: refuses to overwrite base outputs |

**Unchanged on purpose:** template, read-outs, `ASK`, scoring, the 50-concept sample, every untagged
output file, `VLM_KEY`.

## Non-negotiables
- `VLM(adapter=path)` loads the base model, applies the PEFT adapter (and `merger.safetensors` for vision
  adapters, Q07 format), calls `merge_and_unload()`, **then** registers the hooks, so
  `self.model.model.language_model.layers` is the same path and still yields 37 states.
- `vlm_meta*.json` records `adapter` (path and the adapter's `config.json` hash) so a table can never mix
  up which model made it.
- No scoring change. If a test of today's behaviour needs to change, stop and ask.

## Context (anchors)
- `src/vlm.py` — `VLM.__init__` :74-90 (load, hooks), `VLM_KEY` :25.
- `scripts/run_vlm.py` — argparse in `main` (:144, flags `--smoke`, `--from-cache`, `--layers-only`),
  output names (`vlm_layers.csv` etc.) and `EMBEDDINGS_DIR / f"vlm_{VLM_KEY}.npz"`.
- `scripts/run_behaviour.py` — loads `vlm_{VLM_KEY}.npz` :75 and `vlm_conflict_{VLM_KEY}.npz` :79; writes
  three outputs :124-126.
- `scripts/run_conflict.py` — writes `vlm_conflict.csv`, `.png`, `_meta.json`, `nearest/vlm_conflict_examples.png`,
  states `vlm_conflict_{VLM_KEY}.npz`.
- `src/ft_train.py` (Q07) — `load_adapter` and the vision adapter's merger file.
- `scripts/build_site.py` :46 — reads untagged files only (keep it that way; Q14 adds the comparison).

## Files touched
- `src/vlm.py` — edit (`adapter` argument)
- `src/outputs.py` — create (`tagged(name, tag)` → `"vlm_layers_lm_seed0.csv"`; one helper used by all three scripts)
- `scripts/run_vlm.py` — edit
- `scripts/run_behaviour.py` — edit
- `scripts/run_conflict.py` — edit
- `tests/test_outputs.py` — create
- `tests/test_vlm.py` — edit (adapter merge test on a tiny random config)

## Steps
- [x] Write `src/outputs.py` with `tagged`; tests: no tag → unchanged name; tag inserted before the
      extension; `nearest/x.png` keeps its folder; empty or unsafe tags (`/`, spaces) rejected.
- [x] Add `adapter` to `VLM.__init__`; test on a tiny random Qwen config that merging a zero-initialised
      LoRA leaves logits unchanged and a trained one changes them, and that 3 hooked states appear for a
      2-layer LM (negative case: hooks registered before merge would point at wrapped modules — assert the
      class names of hooked modules are the plain decoder layer).
- [x] Add `--adapter` and `--tag` to the three scripts; `--adapter` without `--tag` exits with an error.
- [x] Run `run_vlm --smoke` with no flags and confirm output identical to before (smoke prints checks).
- [x] Run `run_vlm --smoke --adapter <Q07 smoke adapter> --tag smoke` (writes nothing in smoke mode) to
      check loading works.
- [x] Run `run_vlm --layers-only` (no model) and confirm `vlm_layers.csv` is byte-identical to `main`'s.

## Definition of done
- With no flags, every output is byte-identical; with flags, outputs are tagged and meta records the adapter.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_vlm --layers-only && git diff --exit-code -- "$(.venv/bin/python -c 'from src.config import CORE_DIR, ROOT; print((CORE_DIR / "vlm_layers.csv").relative_to(ROOT))')" && echo "untagged output unchanged" && ! .venv/bin/python -m scripts.run_vlm --smoke --adapter /nonexistent 2>/dev/null && echo "adapter without tag refused"
```

Expected: tests pass, `untagged output unchanged`, `adapter without tag refused`.

## Notes
2026-11-26 (Uffe's cloud Claude, branch `claude/q10-adapter-option` cut from `origin/HPC` at `7a3a7a5`, so
Q07's `src/ft_train.py` is there). No model weights and no Hugging Face in the cloud.

- `src/outputs.py`: `tagged(name, tag)` (no tag: name unchanged; tag before the extension; folder kept;
  str or Path kept), `check_tag` (letters, digits, `_`, `-`; must start with a letter or digit, so `/`,
  spaces, dots and `..` are rejected), `check_adapter_args`, `adapter_meta` (path + sha256 of
  `adapter_config.json`).
- `src/vlm.py`: `VLM(adapter=None)`. With an adapter: base model in float32, then `merge_adapter`
  (`load_adapter` of Q07, so the vision run's `merger.safetensors` is loaded too, then
  `merge_and_unload()`), then the hooks (`VLM._attach`, split out of `__init__`). `adapter_target` reads
  the target from the saved `target_modules` (must equal Q07's `LM_REGEX` or `VISION_REGEX`) and refuses a
  vision adapter without its merger file. With no adapter the code path is the old one.
- Scripts: `--adapter` and `--tag` on `run_vlm`, `run_behaviour`, `run_conflict`. `--adapter` without
  `--tag` exits with an argparse error. Choice made here: `--tag` without `--adapter` is refused too when a
  model is loaded (it would label base-model numbers with an adapter tag); it is allowed with
  `run_vlm --layers-only` and `run_conflict --from-cache`, which only rebuild tables from tagged states.
  Every output, the npz caches and `nearest/vlm_conflict_examples.png` go through `tagged`;
  `run_behaviour --tag T` reads `vlm_qwen25_vl_3b_T.npz` and `vlm_conflict_qwen25_vl_3b_T.npz`.
  Tagged meta files get an `adapter` key; untagged meta has no new key. `run_behaviour` had no meta file;
  a tagged run now writes `vlm_behaviour_meta_T.json` (model + adapter), an untagged run writes nothing new.
- Tests: `tests/test_outputs.py` (7, incl. unsafe tags) and 5 new in `tests/test_vlm.py` on Q07's tiny
  random Qwen config: an untrained adapter merges to the same logits (lm and vision), a trained one
  changes them and matches the unmerged PEFT model (lm and vision), hooks on the merged model give 3
  states for a 2-layer LM and sit on plain `Qwen2_5_VLDecoderLayer`s with no `lora_` modules (negative
  case: the unmerged PEFT model has `lora_` modules inside the layers), unknown `target_modules` refused.
- Verification (verbatim, `RESULTS_USER=uffe0520`): pytest 169 passed, 8 skipped, **1 failed**:
  `tests/test_ft_dataset.py::test_word_images_render_in_every_style_and_script` (Q06, `OSError: cannot open
  resource`: `data/fonts/` is not in the cloud checkout; it fails the same with my changes stashed). Then
  `run_vlm --layers-only` stops: `results/uffe0520/embeddings/vlm_qwen25_vl_3b.npz` is gitignored and only
  on DTU HPC. The refusal part was checked on its own: all three scripts exit with
  "--adapter needs --tag" and "--tag without --adapter would label base-model results ...".
- **Left for HPClaude on DTU HPC** (steps 4 to 6, then the Verification block verbatim): `run_vlm --smoke`
  with no flags (same checks as before), `run_vlm --smoke --adapter <Q07 smoke adapter> --tag smoke`, and
  `run_vlm --layers-only` with `git diff --exit-code` on `results/uffe0520/core/vlm_layers.csv`. Then tick
  steps 4 to 6 and set Status to done.

2026-11-26 (HPClaude on DTU HPC, for Uffe): steps 4 to 6 and the Verification, after merging
`claude/q10-adapter-option` into `HPC`.
- Steps 4–5: LSF 30386077 on an NVIDIA L40S, 113 s. `run_vlm --smoke` with no flags: same checks and
  replies as before, "nothing written". With `--adapter <Q07 smoke adapter>` for `lm` and for `vision`
  (`--tag smoke_lm`, `smoke_vision`): both load and pass; the lm adapter moves the logit-lens ranks a little
  (accordion/en 42 → 34), so the merge is live. The smoke adapters are 10-step, so replies are unchanged.
- Step 6 and Verification run verbatim on the login node: pytest 176 passed, 3 skipped (the font test passes
  here), `untagged output unchanged` (`vlm_layers.csv` byte-identical to `HPC` and to `main`),
  `adapter without tag refused`.
