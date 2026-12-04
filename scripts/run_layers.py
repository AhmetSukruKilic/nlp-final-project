"""SPEC Part II D2: word image -> photos at every block of DINOv3-H and CLIP-B/16 (ADR-ZL09).

    python -m scripts.run_layers [--models dinov3_h clip_b16]
    python -m scripts.run_layers --from-cache   # reuse results/<user>/embeddings/layers_<model>.npz

Needs data/photos and data/fonts, as scripts.run_core. Reads results/<user>/core/metrics.csv (last-block
check) and results/uffe0520/core/vlm_layers.csv (Qwen panel and onset rows).
Writes results/<user>/core/: layers.csv, layers_onset.csv, layers.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from scripts.run_core import LANGS, load_photos
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST, ROOT
from src.embed import load_encoder
from src.layers import COLUMNS, block_rows, check_last_block, onset_table, plot_layers
from src.render import render_words

MODELS = ("dinov3_h", "clip_b16")
DEPTH = {"dinov3_h": 32, "clip_b16": 12, "qwen25_vl_3b": 36}
TITLES = {"dinov3_h": "DINOv3-H (32 blocks)", "clip_b16": "CLIP-B/16 vision (12 blocks)"}
QWEN_CSV = ROOT / "results" / "uffe0520" / "core" / "vlm_layers.csv"
PAIRS = tuple((lang, "photo") for lang in LANGS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--from-cache", action="store_true", help="reuse saved per-block embeddings")
    args = ap.parse_args()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    labels = {}
    for lang in LANGS:
        tr = load_translations(lang)
        labels[lang] = [tr[w] for w in words]
    photos = None if args.from_cache else load_photos(manifest)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for key in args.models:
        t0 = time.time()
        cache = EMBEDDINGS_DIR / f"layers_{key}.npz"
        if args.from_cache:
            with np.load(cache) as z:
                if list(z["words"]) != words:
                    raise ValueError(f"{cache} holds other concepts; rerun without --from-cache")
                E = {k: z[k] for k in ("photo", *LANGS)}
        else:
            enc = load_encoder(key)
            E = {"photo": np.stack([enc(p, every_block=True).mean(axis=0) for p in photos])}  # (50, L, D)
            E.update({lang: enc(render_words(labels[lang], lang), every_block=True) for lang in LANGS})
            del enc
            np.savez(cache, words=words, **E)
        rows += block_rows(key, E, PAIRS)
        print(f"{key}: {E['photo'].shape[1]} blocks, {time.time() - t0:.0f} s", flush=True)

    L = pd.DataFrame(rows, columns=COLUMNS)
    L.to_csv(CORE_DIR / "layers.csv", index=False, float_format="%.4f")

    bad = check_last_block(L, pd.read_csv(CORE_DIR / "metrics.csv"))
    if bad:
        print("last block does not reproduce metrics.csv:\n  " + "\n  ".join(bad), file=sys.stderr)
        sys.exit(1)

    Q = pd.read_csv(QWEN_CSV).query("readout == 'last' and pair == 'pixels_photo'")
    onset = pd.concat([onset_table(L, DEPTH),
                       onset_table(Q, DEPTH, block_col="layer")], ignore_index=True)
    onset.to_csv(CORE_DIR / "layers_onset.csv", index=False)

    panels = [(TITLES[k], L[L.model == k], DEPTH[k]) for k in args.models]
    panels.append(("Qwen2.5-VL-3B, last read-out (36 layers)", Q.rename(columns={"layer": "block"}),
                   DEPTH["qwen25_vl_3b"]))
    plot_layers(panels, CORE_DIR / "layers.png")
    print(onset.to_string(index=False))
    print(f"wrote {CORE_DIR / 'layers.csv'} ({len(L)} rows), layers_onset.csv, layers.png")


if __name__ == "__main__":
    main()
