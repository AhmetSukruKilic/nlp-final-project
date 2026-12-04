"""Encoder.every_block: per-block class tokens, last block equal to the default embedding. No downloads."""

import numpy as np
import pytest
import timm

from src.config import MODELS
from src.embed import Encoder


def _images(n=3, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 224, 224, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def untrained():
    return Encoder(MODELS["untrained_vitb"], "cpu")


@pytest.fixture(scope="module")
def tiny_timm():
    real = timm.create_model
    mp = pytest.MonkeyPatch()
    mp.setattr(timm, "create_model",
               lambda *a, **k: real("vit_small_patch16_dinov3", pretrained=False, img_size=224, depth=2))
    try:
        yield Encoder(MODELS["dinov3_h"], "cpu")
    finally:
        mp.undo()


def test_untrained_every_block_shape_and_last(untrained):
    x = _images()
    B = untrained(x, every_block=True)
    assert B.shape == (3, 12, 768) and B.dtype == np.float32
    assert np.array_equal(B[:, -1], untrained(x))


def test_timm_every_block_shape_last_and_no_hooks_left(tiny_timm):
    x = _images()
    B = tiny_timm(x, every_block=True)
    assert B.shape == (3, 2, 384)
    assert np.array_equal(B[:, -1], tiny_timm(x))
    assert len(tiny_timm._model.blocks[0]._forward_hooks) == 0
    assert tiny_timm._pre_norm == {}


def test_batch_size_does_not_change_every_block(untrained):
    x = _images()
    assert np.allclose(untrained(x, batch_size=1, every_block=True), untrained(x, batch_size=32, every_block=True),
                       atol=1e-5)  # CPU matmul gives ~7e-6 between batch sizes, same on the default path


def test_every_block_rejects_wrong_shape(untrained):
    with pytest.raises(ValueError):
        untrained(np.zeros((2, 100, 100, 3), dtype=np.uint8), every_block=True)
