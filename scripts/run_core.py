"""Core test: are three views of one concept close to each other in a vision model?

    English word image  <->  photos        (en_photo: the paper's word-class alignment)
    Mandarin word image <->  photos        (zh_photo)
    Mandarin word image <->  English word image   (zh_en)

    python -m scripts.run_core [--models dinov3_h clip_b16 untrained_vitb]

Needs data/photos (python -m scripts.fetch_photos) and data/fonts (bash scripts/setup.sh).
Writes results/<user>/core/: metrics.csv, ranks.csv, heatmap_<model>.png, words.png, site_data.json.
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
from matplotlib import font_manager
from PIL import Image

from src.compare import correct_ranks, match_gap, permutation_pvalue, similarity, topk_accuracy
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, FONTS, MODELS, N_PERM, PHOTO_MANIFEST, PHOTOS_DIR, SEED
from src.embed import load_encoder
from src.render import render_words

# (query set, candidate set): each query is ranked against all candidates; the match is the same concept.
PAIRS = (("en", "photo"), ("zh", "photo"), ("zh", "en"))
AXIS = {"en": "English word image", "zh": "Mandarin word image", "photo": "mean photo embedding"}


def load_photos(manifest: dict) -> list[np.ndarray]:
    """One (n_photos,224,224,3) uint8 array per concept, in manifest order."""
    out = []
    for c in manifest["concepts"]:
        paths = [PHOTOS_DIR / c["word"] / f"{i:02d}.png" for i in range(len(manifest["photos"][c["word"]]))]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{missing[0]} missing; run: python -m scripts.fetch_photos")
        out.append(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]))
    return out


def tile(images: np.ndarray, per_row: int = 10) -> np.ndarray:
    pad = np.full(((-len(images)) % per_row, *images.shape[1:]), 255, dtype=np.uint8)
    tiles = np.concatenate([images, pad])
    return np.concatenate([np.concatenate(list(tiles[i:i + per_row]), axis=1) for i in range(0, len(tiles), per_row)])


def plot_heatmaps(model: str, sims: dict[str, np.ndarray], labels: dict[str, list[str]], out_path) -> None:
    zh_font = font_manager.FontProperties(fname=str(FONTS["zh"]), size=6)
    n = len(labels["en"])
    size = max(6.5, 0.17 * n + 2)
    fig, axes = plt.subplots(1, len(sims), figsize=(len(sims) * (size + 0.8), size))
    for ax, (pair, S) in zip(axes, sims.items()):
        q, c = pair.split("_")
        lim = np.abs(S).max()
        im = ax.imshow(S, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(n), labels["en"], rotation=90, fontsize=7)  # photo columns are labelled in English
        if q == "zh":
            ax.set_yticks(range(n), labels["zh"], fontproperties=zh_font)
        else:
            ax.set_yticks(range(n), labels["en"], fontsize=7)
        ax.set_xlabel(AXIS[c])
        ax.set_ylabel(AXIS[q])
        ax.set_title(f"{model}, {pair}: centered cosine")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args()
    t0 = time.time()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts = manifest["concepts"]
    zh_of = load_translations()
    missing = [c["word"] for c in concepts if c["word"] not in zh_of]
    if missing:
        raise ValueError(f"no Mandarin word in data/translations_zh.tsv for: {', '.join(missing)}")
    labels = {"en": [c["word"] for c in concepts], "zh": [zh_of[c["word"]] for c in concepts]}
    n = len(concepts)
    photos = load_photos(manifest)
    word_images = {lang: render_words(labels[lang], lang) for lang in ("en", "zh")}

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([tile(word_images["en"]), tile(word_images["zh"])])).save(CORE_DIR / "words.png")

    rows = []
    ranks = {"word": labels["en"], "zh": labels["zh"], "category": [c["category"] for c in concepts]}
    site = {"words": labels["en"], "zh": labels["zh"], "category": ranks["category"],
            "photos_per_concept": manifest["photos_per_concept"], "sample_seed": manifest["sample_seed"],
            "pairs": ["_".join(p) for p in PAIRS], "models": {}}
    for key in args.models:
        t_model = time.time()
        enc = load_encoder(key)
        E = {"photo": np.stack([enc(p).mean(axis=0) for p in photos]),  # (n, D) mean photo embedding
             "en": enc(word_images["en"]), "zh": enc(word_images["zh"])}  # (n, D) one embedding per word image
        del enc
        np.savez(EMBEDDINGS_DIR / f"core_{key}.npz", words=labels["en"], words_zh=labels["zh"], **E)
        sims = {}
        for q, c in PAIRS:
            pair = f"{q}_{c}"
            for variant in ("centered", "raw"):
                S = similarity(E[q], E[c], centered=variant == "centered")
                rows.append({
                    "model": key, "pair": pair, "variant": variant, "n": n,
                    "top1": topk_accuracy(S, 1), "top5": topk_accuracy(S, 5),
                    "chance_top1": 1 / n, "chance_top5": 5 / n,
                    "median_rank": float(np.median(correct_ranks(S))),
                    "match_cos": float(np.diag(S).mean()), "gap": match_gap(S),
                    "p_perm": permutation_pvalue(S, N_PERM, SEED),
                })
            sims[pair] = similarity(E[q], E[c])
            ranks[f"{key}_{pair}"] = correct_ranks(sims[pair])
        site["models"][key] = {pair: np.round(S.astype(float), 3).tolist() for pair, S in sims.items()}
        plot_heatmaps(key, sims, labels, CORE_DIR / f"heatmap_{key}.png")
        print(f"{key}: {time.time() - t_model:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(CORE_DIR / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(ranks).to_csv(CORE_DIR / "ranks.csv", index=False)
    site["metrics"] = json.loads(df[df.variant == "centered"].round(4).to_json(orient="records"))
    (CORE_DIR / "site_data.json").write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")))
    print(df[df.variant == "centered"].drop(columns=["variant", "chance_top1", "chance_top5"])
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{n} concepts, {sum(len(p) for p in photos)} photos, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
