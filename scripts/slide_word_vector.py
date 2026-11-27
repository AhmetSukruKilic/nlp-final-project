"""Slide figure: how the paper (and our legacy pipeline) turns one word into one vector.

    python scripts/slide_word_vector.py [--word lemon] [--bg 4 9] [--imagenette PATH] [--out PATH]

Shows 4 of the variations (2 photo backgrounds x 2 font sizes, sans, white text with black outline),
the phase-scrambled control of one of them, and the averaging step. Images come from the frozen
legacy renderer (legacy/src/render.py: render_word, render_control), so they match what that pipeline
computed. Backgrounds are Imagenette (ImageNet validation) photos listed in
legacy/data/backgrounds/manifest.json, cropped as legacy/src/backgrounds.py does.

Run it as a file, not with -m: it puts legacy/ first on sys.path so `src` is the legacy package.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legacy"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import COLOR_SCHEMES, FONT_SIZES, IMG_SIZE, RenderSetting  # noqa: E402  (legacy)
from src.render import render_clean_bitmap, render_control, render_word  # noqa: E402  (legacy)

FONTS_DIR = next((p for p in (ROOT / "data" / "fonts", ROOT.parents[2] / "data" / "fonts") if p.exists()),
                 ROOT / "data" / "fonts")  # a worktree falls back to the main checkout's fonts
MANIFEST = ROOT / "legacy" / "data" / "backgrounds" / "manifest.json"
DEFAULT_IMAGENETTE = ROOT.parents[2] / ".downloads" / "imagenette" / "imagenette2-320"  # main checkout
INK, MUTED, ACCENT, LINE = "#1d1f22", "#6a6f76", "#2f5d8a", "#d9d6cd"
SEED = 7


def load_background(imagenette: Path, index: int) -> np.ndarray:
    """Resize the short side to IMG_SIZE and center-crop, as legacy prepare_from_imagenette does."""
    entry = json.loads(MANIFEST.read_text())["files"][index]
    path = imagenette / entry["orig"]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; pass --imagenette <imagenette2-320 folder>")
    img = Image.open(path).convert("RGB")
    scale = IMG_SIZE / min(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    left, top = (img.width - IMG_SIZE) // 2, (img.height - IMG_SIZE) // 2
    return np.asarray(img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE)))


def show(ax: plt.Axes, img: np.ndarray, caption: str, edge: str = LINE) -> None:
    ax.imshow(img)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(edge), s.set_linewidth(2)
    ax.set_title(caption, fontsize=13, color=MUTED, pad=6)


def build(word: str, backgrounds: list[np.ndarray], out: Path) -> None:
    fill, stroke = COLOR_SCHEMES[0]
    sans = FONTS_DIR / "NotoSans-Regular.ttf"
    small, large = FONT_SIZES["en"]
    cells = []
    for b, bg in enumerate(backgrounds):
        for size in (small, large):
            s = RenderSetting(font_path=sans, font_size=size, fill=fill, stroke=stroke)
            img, bbox = render_word(bg, word, s, seed=SEED + 10 * b + size)
            cells.append((img, bbox, f"photo {b + 1}, {size} px", bg))
    ctrl_img = render_control(cells[0][3], cells[0][0], cells[0][1], seed=SEED + small)
    clean = render_clean_bitmap(word, sans, 64)
    if clean.ndim == 2:
        clean = np.repeat(clean[..., None], 3, axis=2)

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    fig.text(0.04, 0.925, "How the paper turns a word into one vector", fontsize=30, weight="bold", color=INK)
    fig.text(0.04, 0.875, f"Shown for “{word}”: 4 of the variations (2 photo backgrounds × 2 font sizes)"
             " and the scrambled control of one of them", fontsize=16, color=MUTED)

    # 2 x 2 word images
    x0, y0, w, gap = 0.04, 0.10, 0.14, 0.018
    h, vgap = w * 16 / 9, 0.075
    top_y = y0 + h + vgap
    for k, (img, _, cap, _) in enumerate(cells):
        r, c = divmod(k, 2)
        ax = fig.add_axes([x0 + c * (w + gap), top_y if r == 0 else y0, w, h])
        show(ax, img, cap, ACCENT if k == 0 else LINE)

    # control of the top-left image, straight to the right of the grid
    cx = x0 + 2 * (w + gap) + 0.045
    ax = fig.add_axes([cx, top_y, w, h])
    show(ax, ctrl_img, "control", ACCENT)
    fig.text(cx + w / 2, top_y - 0.03, "of photo 1, 36 px: same photo,\nletters phase-scrambled",
             ha="center", va="top", fontsize=13, color=MUTED)
    fig.patches.append(matplotlib.patches.FancyArrowPatch(
        (x0 + 2 * w + gap + 0.006, top_y + h / 2), (cx - 0.006, top_y + h / 2),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, color=ACCENT, lw=1.8))

    # recipe
    rx = cx + w + 0.045
    fig.text(rx, 0.74, "For every version:", fontsize=17, color=INK, weight="bold")
    fig.text(rx, 0.69, "difference = f(word) − f(control)", fontsize=16, color=INK, family="DejaVu Sans Mono")
    fig.text(rx, 0.655, "f = the vision model; subtracting the control removes\nwhat the photo and the text patch add on their own",
             fontsize=13, color=MUTED, va="top")
    fig.text(rx, 0.53, "Word vector:", fontsize=17, color=INK, weight="bold")
    fig.text(rx, 0.48, f"v({word}) = mean of all differences", fontsize=16, color=ACCENT, family="DejaVu Sans Mono")
    fig.text(rx, 0.44, "Paper: 96 photo backgrounds × 24 typographic\nsettings, then centered over the 200 words.\n"
             "Our first pipeline: 8 settings per background\n(2 fonts × 2 sizes × 2 colours).",
             fontsize=14, color=MUTED, va="top")

    # ours, for contrast
    fig.add_artist(matplotlib.lines.Line2D([rx, 0.96], [0.215, 0.215], transform=fig.transFigure, color=LINE, lw=1.5))
    ax = fig.add_axes([rx, 0.04, 0.085, 0.085 * 16 / 9])
    show(ax, clean, "")
    fig.text(rx + 0.1, 0.165, "Ours: one image, no control", fontsize=16, color=INK, weight="bold", va="top")
    fig.text(rx + 0.1, 0.12, "black on white, one font,\nno averaging", fontsize=14, color=MUTED, va="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


def export_tiles(word: str, backgrounds: list[np.ndarray], out_dir: Path) -> None:
    """Write the slide's pieces as separate PNGs (for the HTML deck): word_<b>_<size>.png, control.png, clean.png."""
    fill, stroke = COLOR_SCHEMES[0]
    sans = FONTS_DIR / "NotoSans-Regular.ttf"
    small, large = FONT_SIZES["en"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for b, bg in enumerate(backgrounds):
        for size in (small, large):
            s = RenderSetting(font_path=sans, font_size=size, fill=fill, stroke=stroke)
            seed = SEED + 10 * b + size
            img, bbox = render_word(bg, word, s, seed=seed)
            Image.fromarray(img).save(out_dir / f"word_{b + 1}_{size}.png")
            if size == small:  # one scrambled control per background, of its small-font version
                Image.fromarray(render_control(bg, img, bbox, seed=seed)).save(out_dir / f"control_{b + 1}.png")
    clean = render_clean_bitmap(word, sans, 64)
    Image.fromarray(clean).save(out_dir / "clean.png")
    print(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=Path, help="write the separate images to this folder instead of the slide")
    ap.add_argument("--word", default="lemon")
    ap.add_argument("--bg", type=int, nargs=2, default=[4, 9], help="two indices into the legacy backgrounds manifest")
    ap.add_argument("--imagenette", type=Path, default=DEFAULT_IMAGENETTE)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "uffe0520" / "slides" / "word_vector_recipe.png")
    args = ap.parse_args()
    backgrounds = [load_background(args.imagenette, i) for i in args.bg]
    if args.tiles:
        export_tiles(args.word, backgrounds, args.tiles)
    else:
        build(args.word, backgrounds, args.out)


if __name__ == "__main__":
    main()
