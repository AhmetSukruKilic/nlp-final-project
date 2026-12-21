import json

import numpy as np
import pytest

import src.textrate as tr
from src.concepts import load_translations
from src.config import PHOTO_MANIFEST, SEED
from src.spelling import spelling_similarity
from src.textrate import (CLASSES, SCRAMBLED, TEST_FONTS, TRAIN_FONTS, paste_word, scramble, text_subset,
                          translit_ru, word_images)

COGNATE = 0.5  # scripts/run_core.py COGNATE

needs_fonts = pytest.mark.skipif(not all(f.exists() for f in TEST_FONTS),
                                 reason="fonts missing in data/fonts/ (run bash scripts/setup.sh)")


def _photo(seed=0, size=224):
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def test_classes_match_manifest_draw():
    concepts = json.loads(PHOTO_MANIFEST.read_text())["concepts"]
    drawn = sorted(np.random.default_rng(0).choice([c["word"] for c in concepts], 10, replace=False))
    assert list(CLASSES) == [str(w) for w in drawn]
    by_word = {c["word"]: c["imagenet_index"] for c in concepts}
    assert tr.CLASS_INDEX == {w: by_word[w] for w in CLASSES}


def test_text_subset_rate_per_class():
    labels = np.repeat(np.arange(10), [30, 31, 32, 33, 34, 35, 36, 37, 38, 39])
    mask = text_subset(labels, 20, 0)
    for c in range(10):
        n = int((labels == c).sum())
        assert mask[labels == c].sum() == round(0.2 * n)
    assert not text_subset(labels, 0, 0).any()
    assert text_subset(labels, 100, 0).all()


def test_text_subset_deterministic_and_seed_varies():
    labels = np.random.default_rng(3).permutation(np.repeat(np.arange(10), 50))
    a, b, c = text_subset(labels, 20, 0), text_subset(labels, 20, 0), text_subset(labels, 20, 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@needs_fonts
def test_paste_changes_pixels_and_keeps_input():
    img = _photo()
    before = img.copy()
    out = paste_word(img, "acorn", np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert np.array_equal(img, before)


@needs_fonts
def test_paste_deterministic():
    img = _photo()
    a = paste_word(img, "pelican", np.random.default_rng(5))
    b = paste_word(img, "pelican", np.random.default_rng(5))
    c = paste_word(img, "pelican", np.random.default_rng(6))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@needs_fonts
def test_paste_only_train_fonts(monkeypatch):
    seen = set()
    real = tr._load_font

    def spy(path, size):
        seen.add(path)
        return real(path, size)

    monkeypatch.setattr(tr, "_load_font", spy)
    rng = np.random.default_rng(0)
    img = _photo(size=224)
    for i in range(200):
        paste_word(img, CLASSES[i % 10], rng)
    assert seen == set(TRAIN_FONTS)
    assert not any(p.name in ("NotoSerif-Regular.ttf", "Caveat.ttf") for p in seen)


@needs_fonts
def test_paste_text_inside_image(monkeypatch):
    # Record the ink box of every draw.text and every rectangle, and check each lies fully inside the image.
    from PIL import ImageDraw
    boxes = []
    real_text, real_rect = ImageDraw.ImageDraw.text, ImageDraw.ImageDraw.rectangle

    def text(self, xy, txt, *args, font=None, **kw):
        boxes.append(self.textbbox(xy, txt, font=font))
        return real_text(self, xy, txt, *args, font=font, **kw)

    def rect(self, xy, *args, **kw):
        boxes.append(tuple(xy))
        return real_rect(self, xy, *args, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", rect)
    img = np.full((224, 224, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(1)
    for i in range(200):
        boxes.clear()
        out = paste_word(img, CLASSES[i % 10], rng)
        assert (out != img).any()
        assert boxes
        for x0, y0, x1, y1 in boxes:
            assert 0 <= x0 and 0 <= y0 and x1 <= 224 and y1 <= 224, (CLASSES[i % 10], boxes)
        tx0, _, tx1, _ = boxes[-1]
        assert tx1 - tx0 <= 0.9 * 224


@needs_fonts
def test_word_images_shape_and_order():
    images, table = word_images("en")
    assert images.shape == (120, 224, 224, 3) and images.dtype == np.uint8
    assert len(table) == 120
    assert list(table.columns) == ["lang", "font", "font_seen", "size", "word", "label"]
    for k in range(12):
        block = table.iloc[10 * k:10 * k + 10]
        assert block["font"].nunique() == 1 and block["size"].nunique() == 1
        assert list(block["label"]) == list(range(10))
        assert list(block["word"]) == list(CLASSES)
    assert set(table.loc[table.font_seen, "font"]) == {f.name for f in TRAIN_FONTS}
    assert table["font_seen"].sum() == 60


@needs_fonts
def test_word_images_ru_words():
    _, table = word_images("ru")
    ru = load_translations("ru")
    assert list(table["word"][:10]) == [ru[w] for w in CLASSES]
    assert (table["lang"] == "ru").all()


def test_translit_ru_lookalikes():
    assert translit_ru("бикини") == "bikini"
    assert translit_ru("Жёлудь") == "zhelud"
    assert translit_ru("щука-1") == "shchuka-1"  # unknown characters kept
    ru = load_translations("ru")
    sim = {w: spelling_similarity(translit_ru(ru[w]), w) for w in CLASSES}
    assert sim["bikini"] == 1.0
    assert sim["bikini"] >= COGNATE and sim["leopard"] >= COGNATE
    assert sim["castle"] < COGNATE and sim["jay"] < COGNATE


def test_scramble_no_letter_in_place():
    for w in CLASSES:
        s = scramble(w, SEED)
        assert sorted(s) == sorted(w)
        assert all(a != b for a, b in zip(s, w))
        assert s not in CLASSES


def test_scrambled_constant_matches_function():
    assert set(SCRAMBLED) == set(CLASSES)
    for w in CLASSES:
        assert SCRAMBLED[w] == scramble(w, SEED)


@needs_fonts
def test_word_images_en_scr():
    images, table = word_images("en_scr")
    assert images.shape[0] == 120 and len(table) == 120
    assert list(table["word"]) == [SCRAMBLED[w] for w in CLASSES] * 12
