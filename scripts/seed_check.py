"""How much do the core-test scores move with the random sample of names?

    python -m scripts.seed_check [--seeds 0 1 2] [--n 50]

Embeds the union of the sampled names once per model (photos read straight from the downloaded
parquet files, nothing written to data/photos), then scores each seed's sample on its own.
Writes results/<user>/core/seed_check.csv.
"""

from __future__ import annotations

import argparse
import io
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src.compare import correct_ranks, match_gap, similarity, topk_accuracy
from src.concepts import sample_concepts
from src.config import CORE_DIR, DOWNLOAD_DIR, IMAGENET_VAL_FILES, IMG_SIZE, MODELS, N_CONCEPTS, PHOTOS_PER_CONCEPT
from src.embed import load_encoder
from src.render import render_words


def read_photos(class_indices: list[int], per_class: int) -> dict[int, np.ndarray]:
    """First `per_class` validation photos of each class, center-cropped: {class: (per_class,224,224,3)}."""
    files = [pq.ParquetFile(DOWNLOAD_DIR / "imagenet_val" / f) for f in IMAGENET_VAL_FILES]
    crop = (256 - IMG_SIZE) // 2
    wanted = set(class_indices)
    out: dict[int, list[np.ndarray]] = {c: [] for c in class_indices}
    for pf in files:
        for g in range(pf.num_row_groups):
            labels = pf.read_row_group(g, columns=["label"]).column("label").to_numpy()
            hits = [i for i, lab in enumerate(labels) if lab in wanted and len(out[lab]) < per_class]
            if not hits:
                continue
            images = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
            for i in hits:
                if len(out[labels[i]]) < per_class:
                    img = Image.open(io.BytesIO(images[i]["bytes"])).convert("RGB")
                    out[labels[i]].append(np.asarray(img.crop((crop, crop, crop + IMG_SIZE, crop + IMG_SIZE))))
    return {c: np.stack(v) for c, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=N_CONCEPTS)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args()
    t0 = time.time()

    samples = {seed: sample_concepts(args.n, seed) for seed in args.seeds}
    union = sorted({c["word"]: c for s in samples.values() for c in s}.values(), key=lambda c: c["word"])
    row_of = {c["word"]: i for i, c in enumerate(union)}
    photos = read_photos([c["imagenet_index"] for c in union], PHOTOS_PER_CONCEPT)
    word_images = render_words([c["word"] for c in union], "en")
    print(f"{len(union)} distinct names over seeds {args.seeds}", flush=True)

    rows = []
    for key in args.models:
        enc = load_encoder(key)
        P_all = np.stack([enc(photos[c["imagenet_index"]]).mean(axis=0) for c in union])
        T_all = enc(word_images)
        del enc
        for seed, sample in samples.items():
            idx = [row_of[c["word"]] for c in sample]
            S = similarity(T_all[idx], P_all[idx])  # centered within this seed's sample
            rows.append({"model": key, "seed": seed, "n": len(idx), "top1": topk_accuracy(S, 1),
                         "top5": topk_accuracy(S, 5), "median_rank": float(np.median(correct_ranks(S))),
                         "match_cos": float(np.diag(S).mean()), "gap": match_gap(S)})
        print(f"{key} done, {time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CORE_DIR / "seed_check.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n{time.time() - t0:.0f} s total. Written to {CORE_DIR / 'seed_check.csv'}")


if __name__ == "__main__":
    main()
