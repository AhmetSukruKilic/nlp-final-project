"""Figures for scripts/nn_decode.py.

language_figures: per language, word image | picture decoded from it | decoded mean photo of the word's
concept | decoded mean photo of the model's pick | the k nearest ImageNet photos. Contains photos, so it
is written under results/<user>/core/nearest/decode/ (gitignored).
contact_sheet: decoded pictures only (no ImageNet photos), safe to commit like generated_*.jpg.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from scripts.nearest_photos import embed_all
from scripts.nn_examples import GREEN, GREY, RED, TILE_IN, _frame, blank
from scripts.run_core import load_photos
from src.concepts import load_translations
from src.config import CORE_DIR, FONTS, LANG_NAMES, PHOTO_MANIFEST
from src.neighbours import nearest_photos
from src.render import render_words

ORANGE = "#e08a1e"
OUTCOME_COLOR = {"true": GREEN, "pick": RED, "neither": ORANGE}
THUMB = 150


def _picture(rel: str | None) -> np.ndarray | None:
    return None if rel is None else np.asarray(Image.open(CORE_DIR / rel).convert("RGB"))


def _show(ax, img: np.ndarray | None, title: str, color: str) -> None:
    if img is None:
        blank(ax)
        return
    ax.imshow(img)
    ax.set_title(title, fontsize=7, color=color)
    _frame(ax, color)


def _context(model: str, langs: list[str], k: int) -> dict:
    """Word images, photos and each word's k nearest photos, centered as in scripts/nn_examples.py."""
    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    per_concept = load_photos(manifest)
    photos = np.concatenate(per_concept)
    photo_class = np.repeat(np.arange(len(words)), [len(p) for p in per_concept])
    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANG_NAMES}
    word_images = {lang: render_words(labels[lang], lang) for lang in LANG_NAMES}
    E = embed_all(model, photos, word_images, force=False)
    return {"photos": photos, "photo_class": photo_class, "word_images": word_images,
            "top": {lang: nearest_photos(E[lang], E["photo"], k) for lang in langs}}


def _row(axes, r: pd.Series, ctx: dict, words: list[str], ceiling: dict[str, str]) -> None:
    """Same tiles and colours as scripts/nn_examples.py, drawn here so its row layout can change freely."""
    i, lang = words.index(r["word"]), r["lang"]
    _show(axes[0], ctx["word_images"][lang][i], f"{r['word']} -> {r['rank1_concept']}", GREY)
    for rank, (ax, j) in enumerate(zip(axes[4:], ctx["top"][lang][i]), start=1):   # 1 = nearest photo
        c = ctx["photo_class"][j]
        _show(ax, ctx["photos"][j], f"{rank}. {words[c]}", GREEN if c == i else RED)
    _show(axes[1], _picture(r["picture"]), f"decode: {r['decoded_as']}", OUTCOME_COLOR[r["outcome"]])
    _show(axes[2], _picture(ceiling[r["word"]]), f"photos of {r['word']}", GREY)
    pick = None if r["right"] else ceiling[r["rank1_concept"]]
    _show(axes[3], _picture(pick), f"photos of {r['rank1_concept']}", GREY)


def language_figures(df: pd.DataFrame, words: list[str], model: str, k: int, out_dir: Path) -> None:
    """One PNG per language: right words first, then wrong ones."""
    out_dir.mkdir(parents=True, exist_ok=True)
    word_rows = df[df["lang"] != "photo"]
    ceiling = dict(zip(df.loc[df["lang"] == "photo", "word"], df.loc[df["lang"] == "photo", "picture"]))
    ctx = _context(model, list(word_rows["lang"].unique()), k)
    for lang, g in word_rows.groupby("lang", sort=False):
        g = g.sort_values("right", ascending=False, kind="stable")
        cols = 4 + k
        fig, axes = plt.subplots(len(g), cols, figsize=(cols * TILE_IN, len(g) * TILE_IN * 1.3), squeeze=False)
        for axrow, (_, r) in zip(axes, g.iterrows()):
            _row(axrow, r, ctx, words, ceiling)
        fig.suptitle(
            f"{model}, {LANG_NAMES[lang]}: word image | picture decoded from it | decoded mean photo of the word's"
            f" concept | decoded mean photo of the model's pick | the {k} nearest photos\n"
            f"label  a -> b: the word for concept a; b is the concept the model picked at rank 1 (a -> a = right)."
            f"  Decode frame and caption: what ConvNeXt sees among the 50 concepts, green = a, red = b,"
            f" orange = neither.\nPhotos 1 to {k}: nearest first, caption = true class, green = a.",
            fontsize=9, y=1.0)
        fig.tight_layout()
        fig.savefig(out_dir / f"{model}_{lang}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def contact_sheet(df: pd.DataFrame, words: list[str]) -> Image.Image:
    """Decoded pictures only: per word row, its decode, then the decoded mean photos of a and of b."""
    rows = df[df["lang"] != "photo"].sort_values(["right"], ascending=False, kind="stable")
    ceiling = dict(zip(df.loc[df["lang"] == "photo", "word"], df.loc[df["lang"] == "photo", "picture"]))
    font = ImageFont.truetype(str(FONTS["en"]), 14)
    left, top = 230, 40
    sheet = Image.new("RGB", (left + 3 * THUMB, top + THUMB * len(rows)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, name in enumerate(("decoded word", "decoded photos of a", "decoded photos of b")):
        d.text((left + j * THUMB + 6, 4), name, fill=(0, 0, 0), font=font)
    d.text((6, 4), "frame: classifier says a (green),\nb (red), neither (orange)", fill=(0, 0, 0), font=font)
    for n, (_, r) in enumerate(rows.iterrows()):
        y = top + n * THUMB
        d.text((6, y + THUMB // 2 - 18), f"{LANG_NAMES[r['lang']]}: {r['word']} -> {r['rank1_concept']}\n"
               f"decoded as {r['decoded_as']}", fill=(0, 0, 0), font=font)
        cells = [(r["picture"], OUTCOME_COLOR[r["outcome"]]), (ceiling[r["word"]], None),
                 (None if r["right"] else ceiling[r["rank1_concept"]], None)]
        for j, (rel, color) in enumerate(cells):
            if rel is None:
                continue
            sheet.paste(Image.open(CORE_DIR / rel).resize((THUMB, THUMB), Image.LANCZOS),
                        (left + j * THUMB, y))
            if color:
                d.rectangle((left + j * THUMB + 1, y + 1, left + (j + 1) * THUMB - 2, y + THUMB - 2),
                            outline=color, width=4)
    return sheet
