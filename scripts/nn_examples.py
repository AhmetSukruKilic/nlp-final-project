"""Side-by-side nearest photos for words a model gets right and words it gets wrong, per language.

    python -m scripts.nn_examples [--models dinov3_h clip_b16] [--n 3] [--k 6] [--concepts 4] [--seed 0]

"Right" means rank 1 against the mean photo of each concept (the headline metric of scripts/run_core.py).
For each example the figure shows the word image, then its k nearest single photos, each captioned with
the photo's class (green = the word's own concept, red = another one).

Two views per model, written to results/<user>/core/nearest/examples/ (gitignored: ImageNet photos):
  <model>_<lang>.png       n right words (left) next to n wrong words (right) for one language
  <model>_concept_<w>.png  one concept the model gets right in English, its word in every language
  <model>_vs_en_<lang>.png the same right and wrong words, each under its English version
Also writes, committed: results/<user>/core/nn_examples.csv (the chosen words and what they matched) and
nn_vs_english.csv (per model and language: how often the rank-1 concept equals English's, with a 95%
interval, and the share of nearest photos shared with English). Run untrained_vitb too: its agreement
with English is the part that spelling alone explains.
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
from PIL import Image

from scripts.nearest_photos import embed_all
from scripts.run_core import load_photos
from src.compare import bootstrap_ci
from src.concepts import load_translations
from src.config import CORE_DIR, LANG_NAMES, MODELS, N_BOOT, PHOTO_MANIFEST, SEED
from src.neighbours import (agreement_with_english, class_means, nearest_photos, pick_concepts, pick_examples,
                            rank1_predictions, topk_overlap)
from src.render import render_words

GREEN, RED, GREY = "#14965a", "#c8323c", "#9aa0a6"
TILE_IN = 1.25  # inches per image tile


ROW_RATIOS = [1, 1, 0.25]      # word image, rank-1 pick, spacer; then one per nearest photo
METHOD = ("Each row:  word image  |  concept the model picks at rank 1 (decided by the MEAN of its 20 photos;"
          " tile shows 4 of them)  |  the {k} nearest SINGLE photos, 1 = nearest.  Green = the word's own concept.")


def mosaic(images: np.ndarray) -> np.ndarray:
    """2x2 grid of the first four images, at the size of one image."""
    h, w = images.shape[1] // 2, images.shape[2] // 2
    small = [np.asarray(Image.fromarray(im).resize((w, h))) for im in images[:4]]
    return np.concatenate([np.concatenate(small[:2], axis=1), np.concatenate(small[2:4], axis=1)])


def draw_row(axes, lang: str, i: int, ctx: dict, title: str) -> None:
    """word image | rank-1 pick (sample of that concept's photos) | spacer | nearest single photos."""
    words, pick = ctx["words"], int(ctx["pred"][lang][i])
    axes[0].imshow(ctx["word_images"][lang][i])
    axes[0].set_title(title, fontsize=8, loc="left")
    _frame(axes[0], GREY)
    ok = GREEN if pick == i else RED
    axes[1].imshow(mosaic(ctx["photos"][ctx["photo_class"] == pick]))
    axes[1].set_title(f"rank 1: {words[pick]}", fontsize=8, color=ok, fontweight="bold")
    _frame(axes[1], ok)
    blank(axes[2])
    top = ctx["top"][lang][i]
    for rank, (ax, j) in enumerate(zip(axes[3:], top), start=1):
        c = ctx["photo_class"][j]
        ax.imshow(ctx["photos"][j])
        color = GREEN if c == i else RED
        ax.set_title(f"{rank}. {words[c]}", fontsize=7, color=color)
        _frame(ax, color)


def _frame(ax, color: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_edgecolor(color)
        side.set_linewidth(3)


def blank(ax) -> None:
    ax.axis("off")


def _grid(rows: int, cols_ratios: list[float], height_per_row: float = 1.3):
    fig, axes = plt.subplots(rows, len(cols_ratios), squeeze=False, gridspec_kw={"width_ratios": cols_ratios},
                             figsize=(sum(cols_ratios) * TILE_IN, rows * TILE_IN * height_per_row))
    return fig, axes


def language_figure(lang, right, wrong, ctx, out_path) -> None:
    """n right examples on the left, n wrong ones on the right."""
    k, n = ctx["k"], max(len(right), len(wrong), 1)
    half = ROW_RATIOS + [1] * k
    fig, axes = _grid(n, half + [0.4] + half)
    w = len(half)
    for r in range(n):
        blank(axes[r, w])
        for start, picks in ((0, right), (w + 1, wrong)):
            row = axes[r, start:start + w]
            if r >= len(picks):
                for ax in row:
                    blank(ax)
                continue
            draw_row(row, lang, picks[r], ctx, f"word: {ctx['words'][picks[r]]}")
    fig.suptitle(f"{ctx['model']}, {LANG_NAMES[lang]}:  left, words picked right at rank 1 ({len(right)});"
                 f"  right, words picked wrong ({len(wrong)})\n" + METHOD.format(k=k), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def concept_figure(i, ctx, out_path) -> None:
    """One concept, one row per language."""
    langs, k = list(ctx["word_images"]), ctx["k"]
    fig, axes = _grid(len(langs), ROW_RATIOS + [1] * k)
    for r, lang in enumerate(langs):
        draw_row(axes[r], lang, i, ctx, LANG_NAMES[lang])
    fig.suptitle(f"{ctx['model']}: '{ctx['words'][i]}' in every language\n" + METHOD.format(k=k).replace(";", ";\n", 1),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def english_figure(lang, picks, ctx, out_path) -> None:
    """Each picked word as a pair of rows: its English version on top, the language below."""
    k, rows = ctx["k"], 2 * len(picks)
    fig, axes = _grid(rows, ROW_RATIOS + [1] * k, 1.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.1 / (rows * TILE_IN * 1.2), bottom=0.005,
                        wspace=0.08, hspace=0.35)
    for r, (i, group) in enumerate(picks):
        draw_row(axes[2 * r], "en", i, ctx, f"English: {ctx['words'][i]}\n({group} in {LANG_NAMES[lang]})")
        draw_row(axes[2 * r + 1], lang, i, ctx, LANG_NAMES[lang])
    fig.suptitle(f"{ctx['model']}: {LANG_NAMES[lang]} words (lower row) under their English versions (upper row)\n"
                 + METHOD.format(k=k).replace(";", ";\n", 1), fontsize=9)
    for r in range(1, len(picks)):                        # rule between pairs
        y = (axes[2 * r - 1, 0].get_position().y0 + axes[2 * r, 0].get_position().y1) / 2
        fig.add_artist(plt.Line2D([0.01, 0.99], [y, y], color=GREY, linewidth=1))
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def english_summary(lang, ctx) -> dict:
    """Agreement of one language with English for one model, with a 95% interval for same_rank1."""
    truth = np.arange(len(ctx["words"]))
    same = ctx["pred"][lang] == ctx["pred"]["en"]
    low, high = bootstrap_ci(same, N_BOOT, SEED)
    overlap = topk_overlap(ctx["top"][lang], ctx["top"]["en"])
    return {"model": ctx["model"], "lang": lang, "n": len(truth),
            "rank1_right": float((ctx["pred"][lang] == truth).mean()),
            "rank1_right_en": float((ctx["pred"]["en"] == truth).mean()),
            **agreement_with_english(ctx["pred"][lang], ctx["pred"]["en"], truth),
            "same_rank1_ci_low": low, "same_rank1_ci_high": high,
            "topk_photo_overlap": float(overlap.mean()), "k": ctx["k"]}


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
    rows, vs_en = [], []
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
            if lang != "en":
                english_figure(lang, [(i, "right") for i in right] + [(i, "wrong") for i in wrong], ctx,
                               out_dir / f"{key}_vs_en_{lang}.png")
                vs_en.append(english_summary(lang, ctx))
            print(f"{key} {lang}: rank-1 right {hits[lang].mean():.2f}", flush=True)
        for i in pick_concepts(hits, args.concepts):
            concept_figure(i, ctx, out_dir / f"{key}_concept_{words[i]}.png")
            rows += [csv_rows("concept", lang, i, "right" if hits[lang][i] else "wrong", ctx) for lang in labels]

    pd.DataFrame(rows).to_csv(CORE_DIR / "nn_examples.csv", index=False)
    summary = pd.DataFrame(vs_en)
    summary.to_csv(CORE_DIR / "nn_vs_english.csv", index=False, float_format="%.4f")
    print(summary[["model", "lang", "rank1_right", "same_rank1", "same_rank1_ci_low", "same_rank1_ci_high",
                   "chance_same_rank1", "both_right", "en_right_x_wrong", "topk_photo_overlap"]].to_string(index=False, float_format="%.2f"))
    print(f"figures in {out_dir}\ntable in {CORE_DIR / 'nn_examples.csv'}")


if __name__ == "__main__":
    main()
