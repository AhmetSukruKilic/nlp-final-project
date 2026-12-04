"""Example word images in all seven languages, and simple statistics of the 350 word images.

    python -m scripts.plot_word_examples

Renders the words with the same code and settings as the main test (src/render.py, src/config.py).
Figure: a few objects (rows) in the seven languages (columns), each image cropped to its middle half in
height so the figure stays small; the width and the text size are as the models see them.
Statistics per language: median word length in characters, how many words were drawn smaller than the
starting font size to fit, and the mean share of dark (text) pixels.
Writes overleaf/figures/word_examples.png and <CORE_DIR>/word_stats.csv.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.config import CORE_DIR, DATA_DIR, FONT_SIZE, FONTS, IMG_SIZE, MAX_TEXT_WIDTH, ROOT
from src.render import render_word

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
NAMES = {"en": "English", "es": "Spanish", "fr": "French", "ru": "Russian", "ar": "Arabic", "ja": "Japanese",
         "zh": "Mandarin"}
OBJECTS = ("lemon", "ant", "volcano")
DARK = 128  # a pixel below this grey value counts as text
OUT_FIG = ROOT / "overleaf" / "figures" / "word_examples.png"


def load_words() -> pd.DataFrame:
    path = DATA_DIR / "translations.tsv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    words = pd.read_csv(path, sep="\t")
    return words.assign(en=words["word"])


def final_font_size(text: str, lang: str) -> int:
    """The font size render_word ends up using (same shrinking rule)."""
    draw = ImageDraw.Draw(Image.new("RGB", (IMG_SIZE, IMG_SIZE)))
    size = FONT_SIZE[lang]
    while True:
        x0, _, x1, _ = draw.textbbox((0, 0), text, font=ImageFont.truetype(str(FONTS[lang]), size))
        if x1 - x0 <= MAX_TEXT_WIDTH or size <= 6:
            return size
        size -= 2


def word_stats(words: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang in LANGS:
        texts = words[lang].tolist()
        sizes = [final_font_size(t, lang) for t in texts]
        ink = [(render_word(t, FONTS[lang], FONT_SIZE[lang]).mean(axis=2) < DARK).mean() for t in texts]
        rows.append({"lang": lang, "n": len(texts), "median_chars": float(np.median([len(t) for t in texts])),
                     "shrunk": sum(s < FONT_SIZE[lang] for s in sizes), "start_size": FONT_SIZE[lang],
                     "mean_ink_share": float(np.mean(ink))})
    return pd.DataFrame(rows)


def plot_examples(words: pd.DataFrame) -> None:
    rows = words.set_index("en").loc[list(OBJECTS)]
    top, bottom = IMG_SIZE // 4, 3 * IMG_SIZE // 4
    fig, axes = plt.subplots(len(OBJECTS), len(LANGS), figsize=(7.0, 1.7))
    for i, obj in enumerate(OBJECTS):
        for j, lang in enumerate(LANGS):
            ax = axes[i, j]
            text = obj if lang == "en" else rows.loc[obj, lang]
            ax.imshow(render_word(text, FONTS[lang], FONT_SIZE[lang])[top:bottom])
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("0.6"), spine.set_linewidth(0.5)
            if i == 0:
                ax.set_title(NAMES[lang], fontsize=8)
            if j == 0:
                ax.set_ylabel(obj, fontsize=8)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.88, bottom=0.01, wspace=0.04, hspace=0.06)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main() -> None:
    words = load_words()
    missing = [o for o in OBJECTS if o not in set(words["en"])]
    if missing:
        raise ValueError(f"objects not in translations.tsv: {missing}")
    plot_examples(words)
    stats = word_stats(words)
    out = CORE_DIR / "word_stats.csv"
    stats.to_csv(out, index=False, float_format="%.4f")
    print(stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {OUT_FIG} and {out}")


if __name__ == "__main__":
    main()
