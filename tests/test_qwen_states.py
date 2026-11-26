import os

os.environ["HF_HUB_OFFLINE"] = "1"  # nothing here may download

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.qwen_states import VISION_STAGES, check_own_slices, lm_states, vision_states, window_order
from src.vlm import VLM


@pytest.fixture(scope="module")
def tiny():
    """A VLM object around a tiny random Qwen2.5-VL: 2 vision blocks of width 32, merger width 48, no download."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    config = Qwen2_5_VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=48,
                           fullatt_block_indexes=[1]),
        text_config=dict(hidden_size=48, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, vocab_size=128, bos_token_id=0, eos_token_id=1,
                         rope_parameters={"rope_type": "default", "mrope_section": [2, 2, 2], "rope_theta": 1e4}),
        bos_token_id=0, eos_token_id=1, image_token_id=2, video_token_id=3, vision_start_token_id=4,
        vision_end_token_id=5)
    torch.manual_seed(0)
    vlm = VLM.__new__(VLM)
    vlm.model = Qwen2_5_VLForConditionalGeneration(config).eval()
    vlm.processor = SimpleNamespace(image_processor=Qwen2VLImageProcessor())
    vlm.device = "cpu"
    return vlm


def noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, 224, 224, 3), dtype=np.uint8)


def pixel_inputs(vlm, images):
    return vlm.processor.image_processor(images=[Image.fromarray(im) for im in images], return_tensors="pt")


def test_vision_states_pools_each_stage_per_image(tiny):
    images = noise(3)
    visual = tiny.model.model.visual
    n_hooks = len(visual._forward_hooks), len(visual.patch_embed._forward_hooks)
    out = vision_states(tiny, images)
    assert tuple(out) == VISION_STAGES
    assert out["S0"].shape == out["S1"].shape == (3, 32) and out["S2"].shape == (3, 48)
    assert all(v.dtype == np.float32 for v in out.values())
    assert (len(visual._forward_hooks), len(visual.patch_embed._forward_hooks)) == n_hooks  # hooks removed
    # Same vectors computed another way: patch embeddings, vision-block output put back in processor order,
    # and the image tokens the language model receives.
    x = pixel_inputs(tiny, images)
    with torch.no_grad():
        s0 = visual.patch_embed(x["pixel_values"]).reshape(3, 256, -1).mean(dim=1)
        rows = visual(x["pixel_values"], grid_thw=x["image_grid_thw"]).last_hidden_state
        s1 = rows[np.argsort(window_order(visual, x["image_grid_thw"]))].reshape(3, 256, -1).mean(dim=1)
        tokens = tiny.model.model.get_image_features(x["pixel_values"], x["image_grid_thw"]).pooler_output
    np.testing.assert_allclose(out["S0"], s0.numpy(), atol=1e-5)
    np.testing.assert_allclose(out["S1"], s1.numpy(), atol=1e-5)
    np.testing.assert_allclose(out["S2"], torch.stack([t.mean(dim=0) for t in tokens]).numpy(), atol=1e-5)
    with pytest.raises(ValueError):
        vision_states(tiny, images[:, :112])


def test_one_image_alone_gives_the_same_vectors_as_in_a_batch(tiny):
    images = noise(3, seed=1)
    images[1] //= 2
    alone = vision_states(tiny, images[:1])
    pair = vision_states(tiny, images[:2])
    by_two = vision_states(tiny, images, batch_size=2)  # the third image runs alone
    all_three = vision_states(tiny, images)
    for s in VISION_STAGES:
        assert not np.allclose(pair[s][0], pair[s][1])
        np.testing.assert_allclose(alone[s][0], pair[s][0], atol=1e-5)
        np.testing.assert_allclose(by_two[s], all_three[s], atol=1e-5)


def test_slice_check_catches_rows_that_cross_images(tiny):
    visual = tiny.model.model.visual
    x = pixel_inputs(tiny, noise(2, seed=2))
    order = window_order(visual, x["image_grid_thw"])
    assert sorted(order) == list(range(512)) and not np.array_equal(order, np.arange(512))
    # window_order is the reorder the forward pass applies before the first vision block
    seen = {}
    hooks = [visual.patch_embed.register_forward_hook(lambda m, a, o: seen.__setitem__("embed", o)),
             visual.blocks[0].register_forward_pre_hook(
                 lambda m, a, kw: seen.__setitem__("block0", a[0] if a else kw["hidden_states"]), with_kwargs=True)]
    try:
        with torch.no_grad():
            visual(x["pixel_values"], grid_thw=x["image_grid_thw"])
    finally:
        for h in hooks:
            h.remove()
    assert torch.equal(seen["block0"], seen["embed"][order])
    check_own_slices(order, [256, 256])
    crossed = order.copy()
    crossed[[10, 300]] = crossed[[300, 10]]  # one row of image 0 swapped with one row of image 1
    with pytest.raises(RuntimeError, match="image 0"):
        check_own_slices(crossed, [256, 256])
    with pytest.raises(RuntimeError, match="permutation"):
        check_own_slices(np.zeros(512, dtype=np.int64), [256, 256])


def test_lm_states_returns_what_vlm_states_returns():
    rng = np.random.default_rng(0)
    given = {r: rng.normal(size=(2, 37, 8)).astype(np.float32) for r in ("last", "mean")}
    calls = []
    vlm = VLM.__new__(VLM)
    vlm.states = lambda images, slots, batch_size=16: calls.append((images, slots)) or given
    images, slots = noise(2), [".", "cat"]
    out = lm_states(vlm, images, slots)
    assert set(out) == {"last", "mean"} and all(out[r] is given[r] for r in out)
    assert len(calls) == 1 and calls[0][0] is images and calls[0][1] == slots


def test_extract_writes_the_frozen_npz_keys(tiny):
    from scripts.run_qwen_states import extract

    langs = ["en", "es", "fr", "ru", "ar", "ja", "zh"]
    expected = ({f"{s}__pixels_{lang}" for s in ("S0", "S1", "S2") for lang in langs}
                | {f"{r}__{route}_{lang}" for r in ("last", "mean") for route in ("pixels", "text") for lang in langs}
                | {"S0__photo", "S1__photo", "S2__photo", "last__photo", "mean__photo"})
    calls = []

    def states(images, slots, batch_size=16):  # row i = mean pixel of image i, in every layer and width
        calls.append(list(slots))
        v = images.reshape(len(images), -1).mean(axis=1).astype(np.float32)
        return {"last": np.tile(v[:, None, None], (1, 37, 4)), "mean": np.tile(-v[:, None, None], (1, 37, 4))}

    tiny.states = states
    try:
        words = noise(2, seed=3)
        photos = [noise(3, seed=4), noise(1, seed=5)]
        H = extract(tiny, {lang: ["cat", "dog"] for lang in langs}, {lang: words for lang in langs}, photos)
    finally:
        del tiny.states
    assert set(H) == expected
    assert calls[0] == [".", "."] and calls[1] == ["cat", "dog"] and len(calls) == 2 * len(langs) + 1
    assert H["S0__pixels_en"].shape == (2, 32) and H["S2__photo"].shape == (2, 48)
    assert H["last__text_zh"].shape == H["mean__text_zh"].shape == H["last__photo"].shape == (2, 37, 4)
    np.testing.assert_allclose(H["last__photo"][:, 0, 0], [photos[0].mean(), photos[1].mean()], rtol=1e-6)
    np.testing.assert_allclose(H["last__text_en"][:, 0, 0], [255, 255])  # typed words go with a blank image
    one = vision_states(tiny, photos[1])
    np.testing.assert_allclose(H["S1__photo"][1], one["S1"][0], atol=1e-5)


def test_smoke_hook_gaps_are_zero_on_a_model_that_works(tiny):
    from scripts.run_qwen_states import hook_gaps

    tiny._inputs = lambda images, slots: pixel_inputs(tiny, images)  # Part V's inputs, image part only
    try:
        gaps = hook_gaps(tiny, noise(2, seed=6))
    finally:
        del tiny._inputs
    assert gaps["pixel_values"] == 0 and gaps["S2"] < 1e-5
