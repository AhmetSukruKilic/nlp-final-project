import numpy as np
import pytest

from src.config import FONT_SIZE, FONTS, MAX_TEXT_WIDTH
from src.render import render_word, render_words

pytestmark = pytest.mark.skipif(not FONTS["en"].exists(), reason="fonts missing; run scripts/setup.sh")


def _ink_width(img):
    cols = np.flatnonzero((img < 128).any(axis=(0, 2)))
    return cols[-1] - cols[0] + 1


def test_white_background_black_centered_text():
    img = render_word("tiger", FONTS["en"], FONT_SIZE["en"])
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8
    assert (img[:20] == 255).all() and (img[-20:] == 255).all()
    ink = np.argwhere((img < 128).any(axis=2))
    assert len(ink) > 100
    assert np.abs(ink.mean(axis=0) - 112).max() < 12


def test_long_word_shrinks_to_fit():
    assert _ink_width(render_word("chrysanthemum", FONTS["en"], FONT_SIZE["en"])) <= MAX_TEXT_WIDTH


def test_deterministic_and_words_differ():
    a = render_words(["tiger", "lion"], "en")
    assert np.array_equal(a, render_words(["tiger", "lion"], "en"))
    assert not np.array_equal(a[0], a[1])


def test_chinese_glyphs_render_not_tofu():
    imgs = render_words(["虎", "狮"], "zh")
    assert not np.array_equal(imgs[0], imgs[1])
    assert ((imgs[0] < 128).any(axis=2)).sum() > 300


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        render_word("", FONTS["en"], 40)
