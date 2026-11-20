"""Render a word as black text centered on a plain white image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import FONT_SIZE, FONTS, IMG_SIZE, MAX_TEXT_WIDTH


def render_word(text: str, font_path: Path, font_size: int) -> np.ndarray:
    """(224,224,3) uint8. Font shrinks in 2 px steps until the text is at most MAX_TEXT_WIDTH wide."""
    if not text:
        raise ValueError("text must be non-empty")
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    size = font_size
    while True:
        font = ImageFont.truetype(str(font_path), size)
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
        if x1 - x0 <= MAX_TEXT_WIDTH or size <= 6:
            break
        size -= 2
    left = (IMG_SIZE - (x1 - x0)) // 2 - x0
    top = (IMG_SIZE - (y1 - y0)) // 2 - y0
    draw.text((left, top), text, font=font, fill=(0, 0, 0))
    return np.asarray(img, dtype=np.uint8)


def render_words(words: list[str], lang: str) -> np.ndarray:
    """(N,224,224,3) uint8 for one language, using that language's font and size from config."""
    return np.stack([render_word(w, FONTS[lang], FONT_SIZE[lang]) for w in words])
