"""SPEC V+4, rendering robustness: does word image -> photos survive another font or font size?

    python -m scripts.run_rendering --smoke             # 3 concepts, sans + hand only, prints, writes nothing
    python -m scripts.run_rendering                     # 4 fonts x 2 size rules x 4 languages, all models
    python -m scripts.run_rendering --models dinov3_h   # a subset (vlm = the Part V model)

Needs the saved photo means of run_core (core_<model>.npz) and run_vlm (vlm_<model>.npz), the Part V
table vlm_layers.csv (for each language's best layer), and the fonts from scripts/setup.sh.
Writes results/<user>/core/: rendering.csv, rendering.png, rendering_examples.png.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from scripts.run_core import tile
from src.compare import bootstrap_ci, correct_ranks, similarity
from src.concepts import load_translations
from src.config import CORE_DIR, DATA_DIR, EMBEDDINGS_DIR, FONT_SIZE, LANG_NAMES, MODELS, N_BOOT, PHOTO_MANIFEST, SEED
from src.embed import load_encoder
from src.render import render_word
from src.vlm import FILLER, VLM, VLM_KEY

LANGS = ("en", "es", "ru", "zh")
_F = DATA_DIR / "fonts"
FONTS = {  # style -> (Latin and Cyrillic, Mandarin)
    "sans": (_F / "NotoSans-Regular.ttf", _F / "NotoSansSC-Regular.otf"),
    "serif": (_F / "NotoSerif-Regular.ttf", _F / "NotoSerifSC-Regular.otf"),
    "bold": (_F / "NotoSans-Bold.ttf", _F / "NotoSansSC-Bold.otf"),
    "hand": (_F / "Caveat.ttf", _F / "MaShanZheng-Regular.ttf"),
}
SIZE_RULES = ("lang", "fixed")
FIXED_SIZE = 64


def size_of(rule: str, lang: str) -> int:
    return FONT_SIZE[lang] if rule == "lang" else FIXED_SIZE


def render_all(labels: dict[str, list[str]], fonts: tuple[str, ...]) -> dict[tuple, np.ndarray]:
    """{(lang, font, size_rule): (n,224,224,3)}."""
    out = {}
    for lang in LANGS:
        for font in fonts:
            path = FONTS[font][1 if lang == "zh" else 0]
            for rule in SIZE_RULES:
                out[lang, font, rule] = np.stack([render_word(w, path, size_of(rule, lang)) for w in labels[lang]])
    return out


def score(Q: np.ndarray, P: np.ndarray) -> dict:
    ranks = correct_ranks(similarity(Q, P))
    low, high = bootstrap_ci(ranks == 1, N_BOOT, SEED)
    return {"n": len(ranks), "top1": float((ranks == 1).mean()), "ci_low": low, "ci_high": high,
            "median_rank": float(np.median(ranks))}


def best_layers() -> dict[str, int]:
    df = pd.read_csv(CORE_DIR / "vlm_layers.csv")
    d = df[(df.readout == "last") & (df.pair == "pixels_photo")].dropna(subset=["top1"])
    return {lang: int(g.sort_values(["top1", "layer"], ascending=[False, True]).layer.iloc[0]) for lang, g in d.groupby("lang")}


def plot(df: pd.DataFrame, out_path) -> None:
    models = list(dict.fromkeys(df.model))
    fonts = list(dict.fromkeys(df.font))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), sharey=True, squeeze=False)
    colors = {"en": "#1f77b4", "es": "#ff7f0e", "ru": "#2ca02c", "zh": "#d62728"}
    for ax, model in zip(axes[0], models):
        for k, lang in enumerate(LANGS):
            for rule, marker in (("lang", "o"), ("fixed", "s")):
                d = df[(df.model == model) & (df.lang == lang) & (df.size_rule == rule)].set_index("font").reindex(fonts)
                x = np.arange(len(fonts)) + (k - 1.5) * 0.12 + (0.04 if rule == "fixed" else -0.04)
                ax.errorbar(x, d.top1, yerr=[d.top1 - d.ci_low, d.ci_high - d.top1], fmt=marker, color=colors[lang],
                            ms=4, lw=0.8, mfc="white" if rule == "fixed" else colors[lang],
                            label=f"{LANG_NAMES[lang]}, {rule} size" if model == models[0] else None)
        ax.axhline(1 / df.n.iloc[0], color="gray", ls=":", lw=1)
        ax.set_xticks(range(len(fonts)), fonts)
        ax.set_title(model, fontsize=11)
        ax.set_ylim(-0.02, 1.02)
    axes[0, 0].set_ylabel("rank-1 share, word image → photos")
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Rendering robustness: font style and size rule (filled: language size; hollow: fixed 64 px)", fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 concepts, sans and hand only; writes nothing")
    ap.add_argument("--models", nargs="+", default=[*MODELS, "vlm"], choices=[*MODELS, "vlm"])
    args = ap.parse_args()
    t0 = time.time()
    words = [c["word"] for c in json.loads(PHOTO_MANIFEST.read_text())["concepts"]]
    if args.smoke:
        words = words[:3]
    n = len(words)
    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANGS}
    fonts = ("sans", "hand") if args.smoke else tuple(FONTS)
    images = render_all(labels, fonts)
    keys = list(images)

    rows = []
    for model in args.models:
        t1 = time.time()
        if model == "vlm":
            layer_of = best_layers()
            with np.load(EMBEDDINGS_DIR / f"vlm_{VLM_KEY}.npz") as z:
                P = z["last__photo"][:n]
            vlm = VLM()
            states = vlm.states(np.concatenate([images[k] for k in keys]), [FILLER] * (n * len(keys)))["last"]
            del vlm
            for i, (lang, font, rule) in enumerate(keys):
                L = layer_of[lang]
                rows.append({"model": VLM_KEY, "lang": lang, "font": font, "size_rule": rule, "layer": L,
                             **score(states[i * n:(i + 1) * n, L], P[:, L])})
        else:
            with np.load(EMBEDDINGS_DIR / f"core_{model}.npz") as z:
                P = z["photo"][:n]
            enc = load_encoder(model)
            E = enc(np.concatenate([images[k] for k in keys]))
            del enc
            for i, (lang, font, rule) in enumerate(keys):
                rows.append({"model": model, "lang": lang, "font": font, "size_rule": rule, "layer": np.nan,
                             **score(E[i * n:(i + 1) * n], P)})
        print(f"{model}: {time.time() - t1:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    if args.smoke:
        print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return
    df.to_csv(CORE_DIR / "rendering.csv", index=False, float_format="%.4f")
    plot(df, CORE_DIR / "rendering.png")
    sheet = [tile(images[lang, font, rule][:8], per_row=8) for lang in LANGS for font in fonts for rule in SIZE_RULES]
    Image.fromarray(np.concatenate(sheet)).save(CORE_DIR / "rendering_examples.png")
    print(df.pivot_table(index=["model", "lang"], columns=["font", "size_rule"], values="top1")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\n{time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
