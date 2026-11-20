"""Core test: is the image of a written word close to photos of the thing it names?

    python -m scripts.run_core [--models dinov3_h clip_b16 untrained_vitb]

Needs data/photos (python -m scripts.fetch_photos) and data/fonts (bash scripts/setup.sh).
Writes results/<user>/core/metrics.csv, ranks.csv, heatmap_<model>.png, words.png.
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

from src.compare import correct_ranks, match_gap, permutation_pvalue, similarity, topk_accuracy
from src.config import CORE_DIR, EMBEDDINGS_DIR, MODELS, N_PERM, PHOTO_MANIFEST, PHOTOS_DIR, SEED
from src.embed import load_encoder
from src.render import render_words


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


def plot_heatmap(model: str, S: np.ndarray, words: list[str], out_path) -> None:
    size = max(6.5, 0.17 * len(words) + 2)
    fig, ax = plt.subplots(figsize=(size + 0.8, size))
    lim = np.abs(S).max()
    im = ax.imshow(S, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(words)), words, rotation=90, fontsize=7)
    ax.set_yticks(range(len(words)), words, fontsize=7)
    ax.set_xlabel("mean photo embedding")
    ax.set_ylabel("word image")
    ax.set_title(f"{model}: centered cosine")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args()
    t0 = time.time()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    n = len(words)
    photos = load_photos(manifest)
    word_images = render_words(words, "en")

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    per_row = 10
    pad = np.full(((-n) % per_row, 224, 224, 3), 255, dtype=np.uint8)
    tiles = np.concatenate([word_images, pad])
    Image.fromarray(np.concatenate([np.concatenate(list(tiles[i:i + per_row]), axis=1)
                                    for i in range(0, len(tiles), per_row)])).save(CORE_DIR / "words.png")

    rows, ranks = [], {"word": words, "category": [c["category"] for c in manifest["concepts"]]}
    for key in args.models:
        t_model = time.time()
        enc = load_encoder(key)
        P = np.stack([enc(p).mean(axis=0) for p in photos])  # (n, D) mean photo embedding per concept
        T = enc(word_images)                                 # (n, D) one embedding per word image
        del enc
        np.savez(EMBEDDINGS_DIR / f"core_{key}.npz", photo_mean=P, word=T, words=words)
        for variant in ("centered", "raw"):
            S = similarity(T, P, centered=variant == "centered")
            rows.append({
                "model": key, "variant": variant, "n": n,
                "top1": topk_accuracy(S, 1), "top5": topk_accuracy(S, 5),
                "chance_top1": 1 / n, "chance_top5": 5 / n,
                "median_rank": float(np.median(correct_ranks(S))),
                "match_cos": float(np.diag(S).mean()), "gap": match_gap(S),
                "p_perm": permutation_pvalue(S, N_PERM, SEED),
            })
        S = similarity(T, P)
        ranks[key] = correct_ranks(S)
        plot_heatmap(key, S, words, CORE_DIR / f"heatmap_{key}.png")
        print(f"{key}: {time.time() - t_model:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(CORE_DIR / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(ranks).to_csv(CORE_DIR / "ranks.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{n} concepts, {sum(len(p) for p in photos)} photos, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
