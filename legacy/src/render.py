"""Render word images and matched phase-randomized control images. See SPEC.md section 6.4."""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import BBOX_PAD, IMG_SIZE, JITTER_PX, MAX_TEXT_WIDTH, STROKE_WIDTH, RenderSetting
from src.vocab import Vocab

BBox = tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    key = (str(font_path), size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(font_path), size)
    return _font_cache[key]


def _seed_for(lang: str, word: str, bg_idx: int, setting_idx: int) -> int:
    return zlib.crc32(f"{lang}|{word}|{bg_idx}|{setting_idx}".encode("utf-8"))


def _fit_font(font_path: Path, text: str, size: int, draw: ImageDraw.ImageDraw) -> tuple[ImageFont.FreeTypeFont, BBox]:
    """Shrink font size until the stroked text bbox width is within MAX_TEXT_WIDTH.

    Returns the font and the unstroked bbox at origin (used for centering)."""
    cur_size = size
    while cur_size > 4:
        font = _get_font(font_path, cur_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        stroked = draw.textbbox((0, 0), text, font=font, stroke_width=STROKE_WIDTH)
        if stroked[2] - stroked[0] <= MAX_TEXT_WIDTH:
            return font, bbox
        cur_size -= 2
    return font, bbox


def render_word(bg: np.ndarray, text: str, s: RenderSetting, seed: int) -> tuple[np.ndarray, BBox]:
    """Render `text` onto a copy of `bg` with setting `s`, seeded `seed`.

    Returns the composed image and the (padded) bounding box used for the control patch.
    """
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)

    font, raw_bbox = _fit_font(s.font_path, text, s.font_size, draw)
    text_w = raw_bbox[2] - raw_bbox[0]
    text_h = raw_bbox[3] - raw_bbox[1]

    rng = np.random.default_rng(seed)
    cx = IMG_SIZE // 2 + int(rng.integers(-JITTER_PX, JITTER_PX + 1))
    cy = IMG_SIZE // 2 + int(rng.integers(-JITTER_PX, JITTER_PX + 1))

    # clamp so the stroked glyph box stays inside the canvas
    margin = STROKE_WIDTH + BBOX_PAD
    left = min(max(cx - text_w // 2, margin), max(margin, IMG_SIZE - margin - text_w))
    top = min(max(cy - text_h // 2, margin), max(margin, IMG_SIZE - margin - text_h))
    x0 = left - raw_bbox[0]
    y0 = top - raw_bbox[1]

    draw.text(
        (x0, y0),
        text,
        font=font,
        fill=s.fill,
        stroke_width=STROKE_WIDTH,
        stroke_fill=s.stroke,
    )

    glyph_bbox = draw.textbbox((x0, y0), text, font=font, stroke_width=STROKE_WIDTH)
    bbox = (
        max(0, glyph_bbox[0] - BBOX_PAD),
        max(0, glyph_bbox[1] - BBOX_PAD),
        min(IMG_SIZE, glyph_bbox[2] + BBOX_PAD),
        min(IMG_SIZE, glyph_bbox[3] + BBOX_PAD),
    )
    return np.array(img), bbox


def phase_randomize_float(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomize a patch (same random phase added to every channel), unclipped float64."""
    h, w = patch.shape[0], patch.shape[1]
    noise = rng.standard_normal((h, w))
    phi = np.angle(np.fft.fft2(noise))
    phi[0, 0] = 0.0

    out = np.empty_like(patch, dtype=np.float64)
    for c in range(patch.shape[2]):
        f_c = np.fft.fft2(patch[..., c].astype(np.float64))
        amp = np.abs(f_c)
        new_f = amp * np.exp(1j * (np.angle(f_c) + phi))
        out[..., c] = np.real(np.fft.ifft2(new_f))
    return out


def phase_randomize(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace a patch's content with a phase-randomized texture, preserving its amplitude spectrum."""
    out = phase_randomize_float(patch, rng)
    # Clipping to [0,255] shifts the mean of high-contrast (glyph) patches. Re-add the lost mean per
    # channel (a DC-only change) and re-clip, a few times, so mean color stays matched.
    target = patch.reshape(-1, patch.shape[2]).mean(axis=0)
    clipped = np.clip(out, 0, 255)
    for _ in range(10):
        err = target - clipped.reshape(-1, patch.shape[2]).mean(axis=0)
        if np.abs(err).max() < 0.25:
            break
        out = out + err
        clipped = np.clip(out, 0, 255)
    return np.rint(clipped).astype(np.uint8)


def render_control(bg: np.ndarray, word_img: np.ndarray, bbox: BBox, seed: int) -> np.ndarray:
    """Build the control image: identical to word_img outside bbox; inside it, the word-image patch
    (background + glyphs) is phase-randomized, so mean color and amplitude spectrum are kept."""
    x0, y0, x1, y1 = bbox
    control = word_img.copy()
    patch = word_img[y0:y1, x0:x1].copy()
    if patch.size == 0:
        return control
    rng = np.random.default_rng(seed ^ 0xC0FFEE)
    control[y0:y1, x0:x1] = phase_randomize(patch, rng)
    return control


def render_pair(bg: np.ndarray, text: str, s: RenderSetting, seed: int) -> tuple[np.ndarray, np.ndarray]:
    word_img, bbox = render_word(bg, text, s, seed)
    control_img = render_control(bg, word_img, bbox, seed)
    return word_img, control_img


def render_clean_bitmap(text: str, font_path: Path, font_size: int, size: int = IMG_SIZE) -> np.ndarray:
    """Black text centered on white, no stroke, no jitter. Used only for SSIM in the visual control."""
    img = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(img)
    font, bbox = _fit_font(font_path, text, font_size, draw)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x0 = size // 2 - text_w // 2 - bbox[0]
    y0 = size // 2 - text_h // 2 - bbox[1]
    draw.text((x0, y0), text, font=font, fill=0)
    return np.array(img)


@dataclass(frozen=True)
class RenderJob:
    word_idx: int
    bg_idx: int
    setting_idx: int
    seed: int


def iter_jobs(vocab: Vocab, n_bg: int, n_settings: int) -> Iterator[RenderJob]:
    for word_idx, word in enumerate(vocab.words):
        for bg_idx in range(n_bg):
            for setting_idx in range(n_settings):
                seed = _seed_for(vocab.lang, word, bg_idx, setting_idx)
                yield RenderJob(word_idx=word_idx, bg_idx=bg_idx, setting_idx=setting_idx, seed=seed)
