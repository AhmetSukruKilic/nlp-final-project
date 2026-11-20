"""Which real photos sit closest to each word image? A decoder without generation.

    python -m scripts.nearest_photos [--models dinov3_h clip_b16 untrained_vitb] [--k 9]

Each word embedding is centered over the words of its language, each photo embedding over all photos;
the photos are then ranked by cosine. Per-photo embeddings are cached in results/<user>/embeddings/.
Writes results/<user>/core/nearest_photos.csv (committed) and
results/<user>/core/nearest/<model>_<lang>.png contact sheets (gitignored: they contain ImageNet photos).
Sheet rows: the word image, then its k nearest photos; a green frame marks a photo of the right class.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image

from scripts.run_core import load_photos
from src.compare import center
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, MODELS, PHOTO_MANIFEST
from src.embed import load_encoder
from src.render import render_words

TILE = 88
GREEN, GREY = (20, 150, 90), (225, 228, 232)


def embed_all(key: str, photos: np.ndarray, word_images: dict[str, np.ndarray], force: bool) -> dict[str, np.ndarray]:
    path = EMBEDDINGS_DIR / f"photos_{key}.npz"
    if path.exists() and not force:
        z = np.load(path)
        if len(z["photo"]) == len(photos) and all(lang in z.files and len(z[lang]) == len(v) for lang, v in word_images.items()):
            return {k: z[k] for k in z.files}
    enc = load_encoder(key)
    E = {"photo": enc(photos), **{lang: enc(imgs) for lang, imgs in word_images.items()}}
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, **E)
    return E


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def framed(img: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = np.asarray(Image.fromarray(img).resize((TILE, TILE), Image.LANCZOS)).copy()
    for edge in (np.s_[:4], np.s_[-4:], np.s_[:, :4], np.s_[:, -4:]):
        out[edge] = color
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--force", action="store_true", help="recompute cached embeddings")
    args = ap.parse_args()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANG_NAMES}
    per_concept = load_photos(manifest)
    photos = np.concatenate(per_concept)
    photo_class = np.repeat(np.arange(len(words)), [len(p) for p in per_concept])
    word_images = {lang: render_words(labels[lang], lang) for lang in labels}
    chance = len(per_concept[0]) / len(photos)

    out_dir = CORE_DIR / "nearest"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.models:
        E = embed_all(key, photos, word_images, args.force)
        P = unit(center(E["photo"]))
        for lang in labels:
            S = unit(center(E[lang])) @ P.T                      # (n_words, n_photos)
            top = np.argsort(-S, axis=1)[:, :args.k]
            sheet = []
            for i, w in enumerate(words):
                right = photo_class[top[i]] == i
                rows.append({"model": key, "lang": lang, "word": w, "shown": labels[lang][i],
                             "nearest_photo_class": words[photo_class[top[i, 0]]],
                             "nearest_is_right": bool(right[0]), "right_in_top_k": int(right.sum()), "k": args.k})
                sheet.append(np.concatenate([framed(word_images[lang][i], GREY)] +
                                            [framed(photos[j], GREEN if ok else GREY) for j, ok in zip(top[i], right)], axis=1))
            Image.fromarray(np.concatenate(sheet)).save(out_dir / f"{key}_{lang}.png")
        print(f"{key} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(CORE_DIR / "nearest_photos.csv", index=False)
    summary = df.groupby(["model", "lang"], sort=False).agg(
        nearest_photo_right=("nearest_is_right", "mean"),
        share_right_in_top_k=("right_in_top_k", lambda s: s.mean() / args.k),
        words_with_any_right=("right_in_top_k", lambda s: (s > 0).mean()))
    print(summary.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"chance for one photo being of the right class: {chance:.3f}\nsheets in {out_dir}")


if __name__ == "__main__":
    main()
