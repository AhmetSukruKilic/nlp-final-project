"""Qwen2.5-VL-3B embeddings at every stage, one code path for the base model and for adapters (ADR-XL11).

Vision stages, one mean-pooled vector per image:

    S0: output of visual.patch_embed (one row per 14x14 patch, before any attention)
    S1: output of the last vision block, before the merger (visual's last_hidden_state)
    S2: output of the merger, the image tokens the language model receives (visual's pooler_output)

A 224x224 image gives 256 patch rows (S0, S1) and 64 merged rows (S2). The vision blocks see the rows in
window-attention order, so S1 comes out in that order; S0 is captured before the reorder and S2 after the
model puts it back. The mean over an image's rows does not depend on their order, as long as no row leaves
the image's own slice; vision_states checks that for every batch.

LM layers: the 37 hidden states of src/vlm.py (VLM.states), unchanged.
"""

from __future__ import annotations

import numpy as np

from src.config import IMG_SIZE
from src.vlm import READOUTS

VISION_STAGES = ("S0", "S1", "S2")   # patch_embed output, ViT output (pre-merger), merger output


def window_order(visual, grid_thw) -> np.ndarray:
    """Row order of the vision blocks' output (S1): row r holds patch order[r] of the processor's order.
    Uses the same window index as the forward pass of the installed transformers."""
    import torch

    try:
        from transformers.vision_utils import get_vision_window_index
    except ImportError:  # older transformers: a method on the vision tower
        index = visual.get_window_index(grid_thw)[0]
    else:
        index = get_vision_window_index(grid_thw, spatial_merge_size=visual.spatial_merge_size,
                                        window_size=visual.window_size, patch_size=visual.patch_size)[0]
    unit = visual.spatial_merge_size ** 2  # the reorder moves whole 2x2 merge units
    return (index.cpu()[:, None] * unit + torch.arange(unit)).reshape(-1).numpy()


def check_own_slices(order: np.ndarray, counts: list[int]) -> None:
    """order[r] = source row of output row r; counts = rows per image, images back to back.
    Raise if order is not a permutation or if a row of one image's slice comes from another image."""
    bounds = np.cumsum([0, *counts])
    order = np.asarray(order)
    if order.shape != (bounds[-1],) or not np.array_equal(np.sort(order), np.arange(bounds[-1])):
        raise RuntimeError(f"row order is not a permutation of {bounds[-1]} rows")
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        if order[a:b].min() < a or order[a:b].max() >= b:
            raise RuntimeError(f"image {i}: rows {a}..{b - 1} take rows from another image")


def vision_states(vlm: "src.vlm.VLM", images: np.ndarray, batch_size: int = 16) -> dict[str, np.ndarray]:
    """(N,224,224,3) uint8 -> {"S0": (N,1280), "S1": (N,1280), "S2": (N,2048)} float32, mean-pooled per image.
    Runs only vlm.model.model.visual (no language model). Works on any VLM instance, base or adapter-merged."""
    import torch
    from PIL import Image

    if images.ndim != 4 or images.shape[1:] != (IMG_SIZE, IMG_SIZE, 3) or images.dtype != np.uint8:
        raise ValueError(f"expected (N,{IMG_SIZE},{IMG_SIZE},3) uint8, got {images.shape} {images.dtype}")
    visual = vlm.model.model.visual
    unit = visual.spatial_merge_size ** 2
    captured = {}

    def keep_embed(module, args, output):
        captured["S0"] = output

    def keep_visual(module, args, output):
        if isinstance(output, tuple):
            captured["S1"], captured["S2"] = output[0], output[1]
        elif hasattr(output, "last_hidden_state") and hasattr(output, "pooler_output"):
            captured["S1"], captured["S2"] = output.last_hidden_state, output.pooler_output
        else:
            raise RuntimeError(f"visual returned {type(output).__name__}; need last_hidden_state and pooler_output")

    out = {s: [] for s in VISION_STAGES}
    hooks = [visual.patch_embed.register_forward_hook(keep_embed), visual.register_forward_hook(keep_visual)]
    try:
        for start in range(0, len(images), batch_size):
            pil = [Image.fromarray(im) for im in images[start:start + batch_size]]
            inputs = vlm.processor.image_processor(images=pil, return_tensors="pt").to(vlm.device)
            grid = inputs["image_grid_thw"]
            counts = grid.prod(-1).tolist()  # patch rows per image
            check_own_slices(window_order(visual, grid), counts)
            captured.clear()
            with torch.no_grad():
                visual(inputs["pixel_values"].type(visual.dtype), grid_thw=grid)
            for stage, sizes in (("S0", counts), ("S1", counts), ("S2", [c // unit for c in counts])):
                rows = captured[stage]
                if rows.shape[0] != sum(sizes):
                    raise RuntimeError(f"{stage}: {rows.shape[0]} rows, expected {sum(sizes)}")
                out[stage].append(torch.stack([p.mean(dim=0) for p in torch.split(rows, sizes)]).float().cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return {s: np.concatenate(out[s]) for s in VISION_STAGES}


def lm_states(vlm: "src.vlm.VLM", images: np.ndarray, slots: list[str]) -> dict[str, np.ndarray]:
    """Thin wrapper over vlm.states: {"last": (N,37,2048), "mean": (N,37,2048)}. Same template and read-out as Part V."""
    states = vlm.states(images, slots)
    return {r: states[r] for r in READOUTS}
