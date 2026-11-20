import numpy as np
import pytest

from src.config import FONTS, FONT_SIZES, COLOR_SCHEMES, MAX_TEXT_WIDTH, RenderSetting
from src.render import phase_randomize, phase_randomize_float, render_pair, render_word


@pytest.fixture
def bg() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)


@pytest.fixture
def setting() -> RenderSetting:
    sans, _ = FONTS["en"]
    size = FONT_SIZES["en"][0]
    fill, stroke = COLOR_SCHEMES[0]
    return RenderSetting(font_path=sans, font_size=size, fill=fill, stroke=stroke)


def test_control_matches_word_outside_bbox(bg, setting):
    word_img, control_img = render_pair(bg, "hello", setting, seed=42)
    _, bbox = render_word(bg, "hello", setting, seed=42)
    x0, y0, x1, y1 = bbox

    mask = np.ones(word_img.shape[:2], dtype=bool)
    mask[y0:y1, x0:x1] = False
    assert np.array_equal(word_img[mask], control_img[mask])
    assert not np.array_equal(word_img[y0:y1, x0:x1], control_img[y0:y1, x0:x1])


def test_phase_randomize_preserves_amplitude_and_mean():
    rng = np.random.default_rng(1)
    patch = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    out_f = phase_randomize_float(patch, np.random.default_rng(2))

    for c in range(3):
        amp_in = np.abs(np.fft.fft2(patch[..., c].astype(np.float64)))
        amp_out = np.abs(np.fft.fft2(out_f[..., c]))
        assert np.allclose(amp_in, amp_out, rtol=1e-6, atol=1e-6)
        assert abs(patch[..., c].mean() - out_f[..., c].mean()) < 1e-6

    out = phase_randomize(patch, np.random.default_rng(2))
    assert out.dtype == np.uint8 and out.shape == patch.shape


def test_seeding_is_deterministic(bg, setting):
    img1, ctrl1 = render_pair(bg, "world", setting, seed=7)
    img2, ctrl2 = render_pair(bg, "world", setting, seed=7)
    assert np.array_equal(img1, img2)
    assert np.array_equal(ctrl1, ctrl2)


def test_long_word_fits_within_max_width(bg, setting):
    _, bbox = render_word(bg, "chrysanthemum", setting, seed=3)
    assert (bbox[2] - bbox[0]) <= MAX_TEXT_WIDTH + 2 * 4  # + BBOX_PAD on each side


def test_bbox_inside_canvas_for_wide_word(bg, setting):
    # clamping means the padded box is never clipped by the canvas edge, so its size is seed-independent
    sizes = set()
    for seed in range(30):
        _, (x0, y0, x1, y1) = render_word(bg, "chrysanthemum", setting, seed=seed)
        sizes.add((x1 - x0, y1 - y0))
    assert len(sizes) == 1
