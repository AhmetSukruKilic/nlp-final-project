# V05 — `src/patching.py`: last-token patch and margins
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` V+2 Causal test (activation patching, :334-339), the reusable code only.

Two parts: a context manager that replaces the last-token hidden state at one layer of a stack of decoder
blocks, and the pure scoring (margins, flips, the third-concept draw) of ADR-VC06/07. V06 runs it on Qwen.

## Before / After

| | Today | After this task |
|---|---|---|
| A caller wants to overwrite the last-token state at layer L for a batch | no code; `VLM` only reads states | `patch_last_token(layers, layer, vectors)` does it for L = 0 (input of block 0) and L ≥ 1 (output of block L), then removes its hook |
| A caller has next-token logits for A vs B | no scoring | `margins`, `patching_row` give `n`, `n_excluded`, `logit_diff_mean`, `flip_share`, `ci_low`, `ci_high` |
| A baseline concept C ∉ {A, B} is needed | — | `third_concept(written, seed)` returns it, deterministically |

**Unchanged on purpose:** `src/vlm.py` and its capture hooks, every existing test.

## Non-negotiables
- Do not edit `src/vlm.py` (qwen-lora Q10 edits it). The patch hook is registered on the `layers`
  `ModuleList` passed in, so tests can use tiny `torch.nn` modules and V06 passes `vlm._lm.layers`.
- The hook must handle a block output that is a tensor or a tuple (as `VLM._keep_output`, src/vlm.py :95),
  modify only position −1, and be removed on exit even after an exception.
- Tests load no model and download nothing.

## Context (anchors)
- `src/vlm.py` — hooks :87-89 (pre-hook with kwargs on `layers[0]` = layer 0; forward hooks on every block =
  layers 1..36), `_keep_input` :92 (input may be `args[0]` or `kwargs["hidden_states"]`), `_keep_output` :95,
  `first_token_ids` :156, `n_layers` :90. `VLM`'s own capture hooks were registered first, so they see the
  unpatched output of the patched block; later blocks see the patch. Callers must clear `vlm._captured`.
- `src/conflict.py` — `derangement` :17 (draw-until-valid pattern for `third_concept`).
- `src/compare.py` — `bootstrap_ci` :45.
- `src/config.py` — `N_BOOT` :65, `SEED` :66.
- ADR-VC05, ADR-VC06, ADR-VC07.

## Files touched
- `src/patching.py` — create
- `tests/test_patching.py` — create

## Steps
- [ ] `patch_last_token(layers, layer: int, vectors: torch.Tensor)` (contextmanager): `layer == 0` →
      `layers[0].register_forward_pre_hook(..., with_kwargs=True)` replacing `hidden_states[:, -1]`
      (positional or keyword); `layer ≥ 1` → `layers[layer - 1].register_forward_hook` replacing
      `out[:, -1]` (tensor) or `out[0][:, -1]` (tuple, return a new tuple). `vectors` shape `(batch, D)`,
      cast to the hidden dtype/device. Raise `ValueError` for `layer` outside `0..len(layers)`.
- [ ] `margins(logits (n, V), a_ids: list[list[int]], b_ids) -> np.ndarray`: max over a's ids minus max over b's.
- [ ] `usable(a_ids, b_ids, clean) -> bool mask`: id sets disjoint and clean margin < 0.
- [ ] `patching_row(clean, patched, mask, n_boot=N_BOOT, seed=SEED) -> dict` with `n`, `n_excluded`,
      `logit_diff_mean`, `flip_share`, `ci_low`, `ci_high` (NaN values and n = 0 when the mask is empty).
- [ ] `third_concept(written, seed) -> np.ndarray`: third[i] ∉ {i, written[i]}, seeded, redraw until valid.
- [ ] Tests: a toy stack of 3 blocks (each `x + 1`, one returning a tuple) — patch at L = 0, 1, 3 changes only
      the last position and every later block sees it; hook removed afterwards (output equals unpatched);
      out-of-range layer raises; margins on hand-made logits; mask drops overlapping ids and clean ≥ 0;
      `patching_row` on a known case (2 of 4 flip → 0.5); empty mask → NaN; `third_concept` valid and
      deterministic for n = 3 and 50.

## Definition of done
- The hook changes exactly one position at exactly one depth and leaves nothing registered.
- Scoring matches ADR-VC06 on hand-computed cases.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q tests/test_patching.py -v | tail -10
```

Expected: the whole suite passes, and the patching tests are listed as passed.

## Notes
