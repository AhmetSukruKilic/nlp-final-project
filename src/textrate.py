"""Text-rate experiment: paste class words into training photos, and make the word images used to test.

Numbers come from `.ledgers/text-rate/DECISIONS.md` (ADR-TR01, TR05, TR06, TR07, TR09, TR14).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.concepts import load_translations
from src.config import DATA_DIR
from src.render import render_word

# ADR-TR01: seed-0 draw of 10 of the paper's 50 concepts, sorted. Labels 0-9 follow this order.
CLASSES = ("accordion", "acorn", "backpack", "bikini", "castle", "crib", "jay", "leopard", "pelican", "scorpion")
CLASS_INDEX = {"accordion": 401, "acorn": 988, "backpack": 414, "bikini": 445, "castle": 483, "crib": 520,
               "jay": 17, "leopard": 288, "pelican": 144, "scorpion": 71}

# ADR-TR06: pasting uses only TRAIN_FONTS; the other two test fonts are never seen in training.
FONT_DIR = DATA_DIR / "fonts"
TRAIN_FONTS = (FONT_DIR / "NotoSans-Regular.ttf", FONT_DIR / "NotoSans-Bold.ttf")
UNSEEN_FONTS = (FONT_DIR / "NotoSerif-Regular.ttf", FONT_DIR / "Caveat.ttf")
TEST_FONTS = TRAIN_FONTS + UNSEEN_FONTS
TEST_SIZES = (32, 52, 72)  # ADR-TR09: start sizes for src.render.render_word
TEST_LANGS = ("en", "ru", "en_scr")

# ADR-TR07: Russian -> Latin, used only for the descriptive look-alike split.
RU_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
}

# ADR-TR14: scramble(word, SEED) for each class word, written out so it never drifts (pinned by a test).
SCRAMBLED = {"accordion": "cnoiarodc", "acorn": "onrac", "backpack": "apkbkcac", "bikini": "inibik",
             "castle": "tselca", "crib": "birc", "jay": "yja", "leopard": "oapdrle", "pelican": "lcinape",
             "scorpion": "oonpicsr"}

# ADR-TR05 pasting parameters.
HEIGHT_RANGE = (0.12, 0.30)  # font size as a share of the image side
MAX_WIDTH_SHARE = 0.9
BOX_PROB = 0.5
BOX_PAD = 4
MIN_CONTRAST = 0.4
MAX_DRAWS = 10_000


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    """One place that opens fonts, so a test can see which files pasting uses."""
    return ImageFont.truetype(str(path), size)


def luminance(rgb) -> float:
    """Relative luminance of an RGB colour given as 0-255 values: 0.2126 R + 0.7152 G + 0.0722 B on 0-1."""
    r, g, b = (np.asarray(rgb, dtype=np.float64) / 255.0)[..., :3].T
    return float(np.mean(0.2126 * r + 0.7152 * g + 0.0722 * b))


def text_subset(labels: np.ndarray, rate: int, seed: int) -> np.ndarray:
    """Boolean mask of the photos that get text: round(rate% of each class), classes in CLASSES order."""
    if not 0 <= rate <= 100:
        raise ValueError(f"rate must be 0-100, got {rate}")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(labels), dtype=bool)
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        pick = rng.choice(len(idx), round(rate / 100 * len(idx)), replace=False)
        mask[idx[pick]] = True
    return mask


def _random_colour(rng: np.random.Generator) -> tuple[int, int, int]:
    return tuple(int(v) for v in rng.integers(0, 256, size=3))


def _colour_far_from(lum: float, rng: np.random.Generator) -> tuple[int, int, int]:
    """Uniform RGB colour, redrawn until its luminance differs from `lum` by at least MIN_CONTRAST."""
    for _ in range(MAX_DRAWS):
        colour = _random_colour(rng)
        if abs(luminance(colour) - lum) >= MIN_CONTRAST:
            return colour
    raise RuntimeError(f"no colour with luminance contrast {MIN_CONTRAST} to {lum:.3f} in {MAX_DRAWS} draws")


def paste_word(img: np.ndarray, word: str, rng: np.random.Generator) -> np.ndarray:
    """A copy of `img` (H, W, 3 uint8) with `word` drawn in, per ADR-TR05. The text (and box) always fits.

    Font from TRAIN_FONTS; font size uniform in HEIGHT_RANGE x side, shrunk in 1 px steps until the text is
    at most MAX_WIDTH_SHARE x side wide; with probability BOX_PROB a filled box (BOX_PAD px) behind the text.
    """
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected (H, W, 3) uint8, got {img.shape} {img.dtype}")
    h, w = img.shape[:2]
    side = min(h, w)
    font_path = TRAIN_FONTS[int(rng.integers(len(TRAIN_FONTS)))]
    size = int(round(rng.uniform(*HEIGHT_RANGE) * side))
    out = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(out)
    while True:
        font = _load_font(font_path, size)
        x0, y0, x1, y1 = draw.textbbox((0, 0), word, font=font)
        if x1 - x0 <= MAX_WIDTH_SHARE * side or size <= 6:
            break
        size -= 1
    tw, th = x1 - x0, y1 - y0
    boxed = bool(rng.random() < BOX_PROB)
    pad = BOX_PAD if boxed else 0
    # Top-left of the text's ink box, so that ink (plus padding) lies fully inside the image.
    left = int(rng.integers(pad, w - tw - pad + 1))
    top = int(rng.integers(pad, h - th - pad + 1))
    text_colour = _random_colour(rng)
    if boxed:
        box_colour = _colour_far_from(luminance(text_colour), rng)
        draw.rectangle((left - pad, top - pad, left + tw - 1 + pad, top + th - 1 + pad), fill=box_colour)
    else:
        region = img[top:top + th, left:left + tw].reshape(-1, 3)
        text_colour = _colour_far_from(luminance(region), rng)
    draw.text((left - x0, top - y0), word, font=font, fill=text_colour)
    return np.asarray(out, dtype=np.uint8)


def translit_ru(word: str) -> str:
    """Lowercase Russian word in Latin letters by RU_TRANSLIT; characters not in the table are kept."""
    return "".join(RU_TRANSLIT.get(ch, ch) for ch in word.lower())


def scramble(word: str, seed: int) -> str:
    """Letters of `word` permuted so no position keeps its letter (ADR-TR14). Fails after MAX_DRAWS tries."""
    rng = np.random.default_rng(seed)
    for _ in range(MAX_DRAWS):
        cand = "".join(word[i] for i in rng.permutation(len(word)))
        if all(a != b for a, b in zip(cand, word)):
            return cand
    raise RuntimeError(f"no derangement of {word!r} in {MAX_DRAWS} draws")


def _test_words(lang: str) -> list[str]:
    if lang == "en":
        return list(CLASSES)
    if lang == "ru":
        ru = load_translations("ru")
        return [ru[w] for w in CLASSES]
    if lang == "en_scr":
        return [SCRAMBLED[w] for w in CLASSES]
    raise ValueError(f"lang must be one of {TEST_LANGS}, got {lang!r}")


def word_images(lang: str) -> tuple[np.ndarray, pd.DataFrame]:
    """(120, 224, 224, 3) uint8 word images and their table, ordered font -> size -> class (ADR-TR09).

    Each consecutive block of 10 is one (font, size) set in CLASSES order. Columns: lang, font, font_seen,
    size, word, label. `word` is what was drawn (Russian word for "ru", scrambled word for "en_scr").
    """
    words = _test_words(lang)
    images, rows = [], []
    for font in TEST_FONTS:
        for size in TEST_SIZES:
            for label, word in enumerate(words):
                images.append(render_word(word, font, size))
                rows.append({"lang": lang, "font": font.name, "font_seen": font in TRAIN_FONTS, "size": size,
                             "word": word, "label": label})
    return np.stack(images), pd.DataFrame(rows)
