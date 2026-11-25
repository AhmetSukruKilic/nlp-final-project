"""Side-by-side nearest photos for words a model gets right and words it gets wrong, per language.

    python -m scripts.nn_examples [--models dinov3_h clip_b16] [--n 3] [--k 6] [--concepts 4] [--seed 0]

"Right" means rank 1 against the mean photo of each concept (the headline metric of scripts/run_core.py).
For each example the figure shows the word image, then its k nearest single photos, each captioned with
the photo's class (green = the word's own concept, red = another one).

Two views per model, written to results/<user>/core/nearest/examples/ (gitignored: ImageNet photos):
  <model>_<lang>.png       n right words (left) next to n wrong words (right) for one language
  <model>_concept_<w>.png  one concept the model gets right in English, its word in every language
Also writes results/<user>/core/nn_examples.csv (committed): the chosen words and what they matched.
Embeddings are cached by scripts/nearest_photos.py in results/<user>/embeddings/photos_<model>.npz.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.nearest_photos import embed_all
from scripts.run_core import load_photos
from src.concepts import load_translations
from src.config import CORE_DIR, LANG_NAMES, MODELS, PHOTO_MANIFEST
from src.neighbours import class_means, nearest_photos, pick_concepts, pick_examples, rank1_predictions
from src.render import render_words

GREEN, RED, GREY = "#14965a", "#c8323c", "#9aa0a6"
TILE_IN = 1.25  # inches per image tile


def draw_row(axes, word_img, photo_imgs, photo_cls, own: int, words: list[str], title: str) -> None:
    """One example: the word image (grey frame) then its nearest photos framed by right/wrong class."""
    axes[0].imshow(word_img)
    axes[0].set_title(title, fontsize=8, loc="left")
    _frame(axes[0], GREY)
    for ax, img, c in zip(axes[1:], photo_imgs, photo_cls):
        ax.imshow(img)
        color = GREEN if c == own else RED
        ax.set_title(words[c], fontsize=7, color=color)
        _frame(ax, color)


def _frame(ax, color: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_edgecolor(color)
        side.set_linewidth(3)


def blank(ax) -> None:
    ax.axis("off")


def language_figure(lang, right, wrong, ctx, out_path) -> None:
    """n right examples on the left, n wrong ones on the right, k photos each."""
    k, n = ctx["k"], max(len(right), len(wrong), 1)
    cols = 2 * (1 + k) + 1                                    # +1 spacer column between the halves
    fig, axes = plt.subplots(n, cols, figsize=(cols * TILE_IN, n * TILE_IN * 1.25), squeeze=False,
                             gridspec_kw={"width_ratios": [1] * (1 + k) + [0.3] + [1] * (1 + k)})
    for r in range(n):
        blank(axes[r, 1 + k])
        for half, picks in ((0, right), (2 + k, wrong)):
            row = axes[r, half:half + 1 + k]
            if r >= len(picks):
                for ax in row:
                    blank(ax)
                continue
            i = picks[r]
            draw_row(row, ctx["word_images"][lang][i], ctx["photos"][ctx["top"][lang][i]],
                     ctx["photo_class"][ctx["top"][lang][i]], i, ctx["words"],
                     f"{ctx['words'][i]} -> {ctx['words'][ctx['pred'][lang][i]]}")
    fig.text(0.25, 0.995, f"rank 1 right ({len(right)})", ha="center", va="top", color=GREEN, fontsize=11)
    fig.text(0.75, 0.995, f"rank 1 wrong ({len(wrong)})", ha="center", va="top", color=RED, fontsize=11)
    fig.suptitle(f"{ctx['model']}, {LANG_NAMES[lang]}: word image, then its {k} nearest photos",
                 y=1.04, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def concept_figure(i, ctx, out_path) -> None:
    """One concept, one row per language."""
    langs, k = list(ctx["word_images"]), ctx["k"]
    fig, axes = plt.subplots(len(langs), 1 + k, figsize=((1 + k) * TILE_IN, len(langs) * TILE_IN * 1.25),
                             squeeze=False)
    for r, lang in enumerate(langs):
        mark = "right" if ctx["pred"][lang][i] == i else f"wrong: {ctx['words'][ctx['pred'][lang][i]]}"
        draw_row(axes[r], ctx["word_images"][lang][i], ctx["photos"][ctx["top"][lang][i]],
                 ctx["photo_class"][ctx["top"][lang][i]], i, ctx["words"], f"{LANG_NAMES[lang]} ({mark})")
    fig.suptitle(f"{ctx['model']}: '{ctx['words'][i]}' in every language", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def csv_rows(view, lang, i, group, ctx) -> dict:
    top = ctx["top"][lang][i]
    return {"model": ctx["model"], "view": view, "lang": lang, "word": ctx["words"][i],
            "shown": ctx["labels"][lang][i], "group": group,
            "rank1_concept": ctx["words"][ctx["pred"][lang][i]],
            "nearest_photo_classes": ";".join(ctx["words"][c] for c in ctx["photo_class"][top]),
            "right_in_top_k": int((ctx["photo_class"][top] == i).sum()), "k": ctx["k"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["dinov3_h", "clip_b16"], choices=list(MODELS))
    ap.add_argument("--n", type=int, default=3, help="right and wrong examples per language")
    ap.add_argument("--k", type=int, default=6, help="nearest photos per example")
    ap.add_argument("--concepts", type=int, default=4, help="concepts for the cross-language view")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.n < 1 or args.k < 1 or args.concepts < 0:
        ap.error("--n and --k must be at least 1, --concepts at least 0")

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANG_NAMES}
    per_concept = load_photos(manifest)
    photos = np.concatenate(per_concept)
    photo_class = np.repeat(np.arange(len(words)), [len(p) for p in per_concept])
    word_images = {lang: render_words(labels[lang], lang) for lang in labels}

    out_dir = CORE_DIR / "nearest" / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.models:
        E = embed_all(key, photos, word_images, force=False)
        means = class_means(E["photo"], photo_class, len(words))
        pred = {lang: rank1_predictions(E[lang], means) for lang in labels}
        ctx = {"model": key, "k": args.k, "words": words, "labels": labels, "word_images": word_images,
               "photos": photos, "photo_class": photo_class, "pred": pred,
               "top": {lang: nearest_photos(E[lang], E["photo"], args.k) for lang in labels}}
        hits = {lang: pred[lang] == np.arange(len(words)) for lang in labels}
        for lang in labels:
            right, wrong = pick_examples(hits[lang], args.n, args.seed)
            language_figure(lang, right, wrong, ctx, out_dir / f"{key}_{lang}.png")
            rows += [csv_rows("language", lang, i, "right", ctx) for i in right]
            rows += [csv_rows("language", lang, i, "wrong", ctx) for i in wrong]
            print(f"{key} {lang}: rank-1 right {hits[lang].mean():.2f}", flush=True)
        for i in pick_concepts(hits, args.concepts):
            concept_figure(i, ctx, out_dir / f"{key}_concept_{words[i]}.png")
            rows += [csv_rows("concept", lang, i, "right" if hits[lang][i] else "wrong", ctx) for lang in labels]

    pd.DataFrame(rows).to_csv(CORE_DIR / "nn_examples.csv", index=False)
    print(f"figures in {out_dir}\ntable in {CORE_DIR / 'nn_examples.csv'}")


if __name__ == "__main__":
    main()
