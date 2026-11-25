# C11 report — Shared Qwen embedding extraction (code and tests), lane C

Status: DONE_WITH_CONCERNS (code and tests done; the run is pending on Ahmet's Mac, as Kenji decided).
Branch `crosslang-cosine-c`. First merged `crosslang-cosine` (fast-forward to `2c8ef0c`, brings ADR-XL12).
Commit: `7a43732 C11: Shared Qwen embedding extraction (code and tests)` (4 files; no AI attribution lines).

## What was built

| File | What |
|---|---|
| `src/qwen_states.py` | `VISION_STAGES`, `vision_states(vlm, images, batch_size=16)`, `lm_states(vlm, images, slots)`: signatures and docstrings verbatim from the task file. Helpers `window_order(visual, grid_thw)` and `check_own_slices(order, counts)`. |
| `scripts/run_qwen_states.py` | Docstring lists commands. `--smoke` (3 concepts, 2 photos each, writes nothing; also runs `hook_gaps` checks). Full run writes `EMBEDDINGS_DIR/qwen_states_qwen25_vl_3b.npz` and then `CORE_DIR/qwen_states_meta.json` itself. |
| `tests/test_qwen_states.py` | 6 offline tests on a tiny random `Qwen2_5_VLConfig` model (`HF_HUB_OFFLINE=1`, local `Qwen2VLImageProcessor()`, stubs built with `VLM.__new__`). |
| task file | Steps 1, 2 and hygiene ticked; Status `in_progress (code done, run pending on Ahmet's Mac)`; `## Notes` has the implementation notes and the "Run on Ahmet's Mac" block. |

npz keys (56 arrays): `words` (50), `langs` (7); `S0/S1/S2__pixels_{lang}` and `S0/S1/S2__photo` (50, D);
`{last,mean}__pixels_{lang}`, `{last,mean}__text_{lang}` (ADR-XL12), `{last,mean}__photo` (50, 37, 2048).
About 455 MB uncompressed (`np.savez`, as Part V). The script checks the key set and the shapes, and that
everything is finite, before saving.

Meta json (written by the script, full run only): model, key, file, sha256, `git describe --always --dirty
--abbrev=40`, template, filler, image tokens, n, langs, vision stages, read-outs, photos per concept, device,
transformers and torch versions, keys with shapes.

LM arrays: `lm_states` = `vlm.states(images, slots)` with its default batch size, returning `last` and `mean`.
The script's `extract` makes the same `states` calls as `scripts/run_vlm.py` `extract` (per language: word
images + FILLER, then blank images + typed words; then all 1,000 photos in one call, mean per concept), so the
batches match Part V. The vision pass runs on the word images and on each photo (mean per concept of the
pooled vectors).

## S0/S1/S2 in transformers 5.24.1 (torch 2.15.0)

File: `.venv/lib/python3.11/site-packages/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`.

- Vision forward `Qwen2_5_VisionTransformerPretrainedModel.forward` :430-489 (wrapped by
  `@merge_with_config_defaults` and `@capture_outputs`).
- Window index: `get_vision_window_index(...)` :445, imported from `transformers/vision_utils.py:130`; it
  offsets every image's indices by the merge units before it (vision_utils.py :180, :183), so the reorder
  stays inside each image.
- `hidden_states = self.patch_embed(hidden_states)` :456. `Qwen2_5_VisionPatchEmbed.forward` :116-121
  returns `(sum t*h*w, hidden_size)` = (N*256, 1280), rows in the processor's order.
- Window reorder after that: `permute_input_for_window_attn` :422-426 (moves whole 2x2 merge units),
  applied :459. Blocks :466-478.
- `reverse_indices = torch.argsort(window_index)` :482, `self.merger(hidden_states)` :483, reorder back :484.
- Returns `BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=merged_hidden_states)`
  :486-488: `last_hidden_state` = block output before the merger, in window order; `pooler_output` = merger
  output (N*64, 2048), in the processor's order. With `return_dict=False`, `capture_outputs` returns a tuple
  (`utils/output_capturing.py` :383-384).
- Non-flash vision attention runs each `cu_seqlens` chunk on its own (:316), so batched images do not
  attend to each other.

Hooks (definitions unchanged): S0 = forward hook on `visual.patch_embed`; S1 = `last_hidden_state`, S2 =
`pooler_output` from a forward hook on `visual` (accepts the tuple form too; anything else raises). The code
calls only `vlm.model.model.visual(pixel_values.type(visual.dtype), grid_thw=image_grid_thw)`, the same cast
as `get_image_features` (:1076). Hooks are registered per call and removed in `finally`.

Pooling: per batch, `counts = image_grid_thw.prod(-1)` (256 per 224 px image). S0 and S1 are averaged over
each image's `counts[i]` rows, S2 over `counts[i] // 4` (64) rows (`torch.split` + mean, float32). Before
the forward, `window_order` rebuilds S1's row order with the same window-index function and arguments as the
forward pass (fallback for older transformers: `visual.get_window_index`, untested here), and
`check_own_slices` raises `RuntimeError` unless it is a permutation where every image's rows come from its own
slice. Then the mean per slice is order-free.

Correction to the task file's trap note (recorded in Notes): in 5.24.1 only S1 is in window order. S0 is
captured before the reorder, and S2 after it is undone.

Pixel inputs: `vlm.processor.image_processor(images=pil, return_tensors="pt")`. `VLM._inputs` reaches the
image processor with the same kwargs (`padding=True` is not an image kwarg; `Qwen2_5_VLProcessor` sets no
image defaults), so the vision pass sees Part V's `pixel_values`. `--smoke` checks both points on the real
model: `pixel_values` equal to `vlm._inputs(...)`'s (gap must be 0), and pooled S2 equal to the mean of
`get_image_features` per image (the image tokens the LM gets; gap must be < 1e-4).

## Tests

```
$ .venv/bin/python -m pytest -q tests
57 passed in 4.68s        # 51 existing + 6 new
$ .venv/bin/python -m pytest tests/test_qwen_states.py -v
test_vision_states_pools_each_stage_per_image PASSED
test_one_image_alone_gives_the_same_vectors_as_in_a_batch PASSED
test_slice_check_catches_rows_that_cross_images PASSED
test_lm_states_returns_what_vlm_states_returns PASSED
test_extract_writes_the_frozen_npz_keys PASSED
test_smoke_hook_gaps_are_zero_on_a_model_that_works PASSED
$ .venv/bin/python -m scripts.run_qwen_states --help
usage: run_qwen_states.py [-h] [--smoke]
  --smoke     3 concepts, 2 photos each; prints checks, writes nothing
```

The task's tests (1)-(4) map to the first four. (1) also checks that S0, S1 and S2 equal the patch embeddings,
the block output put back in order, and the `get_image_features` mean, and that the hooks are removed. (2) also
checks batch size 2 against 16. (3) also checks that `window_order` is exactly the reorder the forward applies
before block 0 (pre-hook on `blocks[0]`). The two extra tests cover the frozen npz key list through the
script's `extract` (stubbed `states`) and the smoke checks. Nothing is downloaded; the tiny model builds in
about 2.6 s.

## Run on Ahmet's Mac (copied in the task file's Notes)

Use a checkout that contains the C11 commit (`crosslang-cosine` after the controller's merge, or `main` after
the PR), with a clean tree. Run no other Qwen job (and no unCLIP decode) at the same time.

```bash
.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)"   # must be results/ahmetsukrukilic/core
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.run_qwen_states --smoke                    # a few minutes, writes nothing
nohup .venv/bin/python -m scripts.run_qwen_states > qwen_states.log 2>&1 &   # about 1.5-2 h; in Claude Code use run_in_background
# then the task file's Verification command
```

Check: smoke prints the Part V template, 64 image tokens, 37 layers, `pixel_values ... max gap 0.00e+00`,
S2 gap below 1e-4, shapes `[3, 1280]` / `[3, 2048]` / `[3, 37, 2048]`, and `smoke test passed`. The full run
logs `en: done` ... `zh: done`, `56 arrays, 50 concepts` and the sha256. Verification prints `C11 ok: 56
arrays; Part V reproduced for en, es, ru, zh`. Then commit only `results/ahmetsukrukilic/core/qwen_states_meta.json`,
put the npz on the team drive, and write its path in the task's Notes.

## Concerns

- Not run on the real model (by decision). The hook placement is checked against the installed 5.24.1 file
  and on a tiny model. The `--smoke` checks (pixel_values gap 0, S2 against `get_image_features`) are the
  first test on the real 3B model.
- Ahmet's transformers version is unknown here (qwen-lora REFERENCE says 5.23). If `vision_utils` is
  missing there, `window_order` falls back to `visual.get_window_index` (untested). If `visual` returns a
  plain tensor (old 4.x), the hook raises a clear error instead of writing wrong arrays. The meta records the
  version.
- The reproduction check is exact only if batching and hardware match Part V. The calls match `run_vlm.extract`
  one for one, and the run is on the same Mac (MPS), but a near-tie in top-1 could still flip.
- The type hint `vlm: "src.vlm.VLM"` is kept verbatim from the frozen interface. A linter may flag `src` as
  undefined inside the string; there is no linter config in the repo. The frozen `lm_states` docstring line
  is 121 characters long.
- `--smoke` uses 2 photos per concept (as `run_vlm --smoke`); the task says only "3 concepts".
