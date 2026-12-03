# Q10 — Adapter option in the evaluation scripts
REPO: this · Depends: Q02, Q07 · Status: todo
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
- [ ] Write `src/outputs.py` with `tagged`; tests: no tag → unchanged name; tag inserted before the
      extension; `nearest/x.png` keeps its folder; empty or unsafe tags (`/`, spaces) rejected.
- [ ] Add `adapter` to `VLM.__init__`; test on a tiny random Qwen config that merging a zero-initialised
      LoRA leaves logits unchanged and a trained one changes them, and that 3 hooked states appear for a
      2-layer LM (negative case: hooks registered before merge would point at wrapped modules — assert the
      class names of hooked modules are the plain decoder layer).
- [ ] Add `--adapter` and `--tag` to the three scripts; `--adapter` without `--tag` exits with an error.
- [ ] Run `run_vlm --smoke` with no flags and confirm output identical to before (smoke prints checks).
- [ ] Run `run_vlm --smoke --adapter <Q07 smoke adapter> --tag smoke` (writes nothing in smoke mode) to
      check loading works.
- [ ] Run `run_vlm --layers-only` (no model) and confirm `vlm_layers.csv` is byte-identical to `main`'s.

## Definition of done
- With no flags, every output is byte-identical; with flags, outputs are tagged and meta records the adapter.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_vlm --layers-only && git diff --exit-code -- "$(.venv/bin/python -c 'from src.config import CORE_DIR, ROOT; print((CORE_DIR / "vlm_layers.csv").relative_to(ROOT))')" && echo "untagged output unchanged" && ! .venv/bin/python -m scripts.run_vlm --smoke --adapter /nonexistent 2>/dev/null && echo "adapter without tag refused"
```

Expected: tests pass, `untagged output unchanged`, `adapter without tag refused`.

## Notes
