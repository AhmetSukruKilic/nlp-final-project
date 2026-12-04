# Z01 — Every block's class token from `src/embed.py`
REPO: this · Depends: — · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "Order and split" → "New code": "`src/embed.py` gains an option to return
every block's class token" (needed by D2, "Where in the network").

The encoders return only the final block's class token today. This task adds an opt-in way to get the class
token after every transformer block in one forward pass, for the three Part I models. Z02 uses it.

## Before / After

| | Today | After this task |
|---|---|---|
| A script asks an encoder for per-block vectors | impossible; only `(N, D)` final-block vectors | `enc(images, every_block=True)` returns `(N, L, D)`: DINOv3-H L=32, CLIP-B/16 and untrained ViT-B L=12 |
| The last block of that output | — | identical to `enc(images)` (same floats) |
| Every existing caller (`run_core`, `seed_check`, `nearest_photos`, `run_rendering`, `generate`, `src/vlm.py`'s `pick_device`) | `(N, D)` vectors | the same bytes, same speed, no hooks left on the model |

**Unchanged on purpose:** `pick_device`, `load_encoder`, `Encoder.__init__`, the default path of
`_forward`, the signature's existing positional order (`images, batch_size`), the input check, and
`metrics.csv`.

## Non-negotiables
- Default `every_block=False`; the `False` path must execute exactly today's code (ADR-ZL02).
- Hooks for the timm model are registered inside the `every_block=True` call and removed in a `finally`,
  so an exception cannot leave them attached.
- Block order 1..L; no embedding-layer entry (HF `hidden_states[0]` is dropped).
- Tests must not download weights.

## Context (anchors)
- `src/embed.py`
  - `Encoder.__init__` :21–48; timm pre-norm hook on `self._model.norm` :34 (stays).
  - `_forward` :50–59: timm path :54–56 (`forward_features`, then pops the pre-norm tensor), HF path :58
    (`hidden_states[-1][:, 0]`).
  - `__call__` :61–65: shape check, batching by `BATCH_SIZE`.
  - `pick_device` :12–17 — imported by `src/vlm.py` :78, `scripts/generate.py` :38, `scripts/nn_decode.py`
    :165. Do not touch.
- timm Eva (`.venv/lib/python3*/site-packages/timm/models/eva.py`) `forward_features` :1141–1178 loops
  `self.blocks`; output of `blocks[-1]` is the input of `self.norm`. Block outputs are `(B, 1+4+256, D)`
  for DINOv3 (class, 4 registers, patches); class = index 0.
- HF CLIP vision / ViT: `output_hidden_states=True` gives L+1 tensors; index i ≥ 1 = output of block i.
- Callers that must stay identical: `scripts/run_core.py` :124–126, `scripts/seed_check.py` :66–68,
  `scripts/nearest_photos.py` :38–39, `scripts/run_rendering.py` :131–132, `scripts/generate.py` :80–81.
  None changes in this task.
- There is no `tests/test_embed.py` today.

## Files touched
- `src/embed.py` — edit (keyword `every_block` on `__call__`, a private `_forward_blocks`)
- `tests/test_embed.py` — create

## Steps
- [x] Add `_forward_blocks(self, images) -> np.ndarray` returning `(B, L, D)` float32: timm — register a
      forward hook on each `self._model.blocks[i]` that stores `out[:, 0]`, call `forward_features`, pop the
      pre-norm entry so `_pre_norm` stays empty, remove hooks in `finally`, stack in block order; HF —
      `self._model(pixel_values=x, output_hidden_states=True).hidden_states[1:]`, take `[:, 0]` of each,
      stack on axis 1. Same normalisation lines as `_forward` (`/255`, mean/std).
- [x] `__call__(self, images: np.ndarray, batch_size: int = BATCH_SIZE, every_block: bool = False)`: same input check; if
      `every_block`, concatenate `_forward_blocks` over batches, else today's expression unchanged.
- [x] Docstring: one added line in the module docstring and in `__call__` describing `every_block`.
- [x] Tests in `tests/test_embed.py` (use 2–3 random uint8 images, CPU):
      - untrained: `Encoder(MODELS["untrained_vitb"], "cpu")`; `enc(x, every_block=True)` has shape
        `(n, 12, 768)` and `[:, -1]` equals `enc(x)` exactly (`np.array_equal`).
      - timm without download: monkeypatch `timm.create_model` so `Encoder(MODELS["dinov3_h"], "cpu")` gets
        `real_create_model("vit_small_patch16_dinov3", pretrained=False, img_size=224, depth=2)`; shape
        `(n, 2, 384)`, `[:, -1] == enc(x)`, and after the call `len(enc._model.blocks[0]._forward_hooks) == 0`
        and `enc._pre_norm == {}`.
      - `batch_size=1` and `batch_size=32` give the same `every_block` output (to 1e-6).
      - negative case: `every_block=True` on a wrong-shape input raises `ValueError` like today.
- [x] Grep check: `git diff --stat main -- scripts/ src/vlm.py src/config.py` is empty.

## Definition of done
- Per-block vectors exist for all three model loaders; last block equals today's embedding exactly.
- No existing caller or `pick_device` changed; 51 old tests plus the new ones pass.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q tests/test_embed.py -v \
  && test -z "$(git diff --name-only main -- scripts/ src/vlm.py src/config.py src/compare.py)" \
  && grep -n "every_block: bool = False" src/embed.py
```

Expected: all tests pass (51 + the new ones), no changed file listed, one grep hit.

## Notes
2026-12-04 (Ahmet's Claude, for M005). `Encoder.__call__(..., every_block=False)`, private
`_forward_blocks`; timm hooks on every block are added inside the call and removed in `finally`, the
pre-norm entry is popped. 4 new tests, 91 pass in all. Batch-size test uses `atol=1e-5`, not 1e-6: CPU
matmul differs by about 7e-6 between batch 1 and batch 32 on values up to 5, and today's default path
shows the same 7e-6, so it is float noise, not this change. The diff check lists `scripts/build_site.py`
only because of an older uncommitted local edit of Ahmet's, which is not part of this branch.
