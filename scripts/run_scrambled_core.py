"""Scrambled-English control for the core test: does a model match "nomel" to lemon photos as well as "lemon"?

    python -m scripts.run_scrambled_core [--models dinov3_h clip_b16 untrained_vitb]

Each of the 50 English concept names gets its letters shuffled so no letter keeps its place, with the same
rule and seed as the text-rate control (src.textrate.scramble, ADR-TR14). The scrambled word is rendered
exactly like the English word image (src.render.render_words, "en"), encoded, and ranked against the cached
photo averages from scripts/run_core.py (results/<user>/embeddings/core_<model>.npz), centered cosine,
rank 1 among 50 (chance 0.02). The English row is recomputed from the same cache as a check against
metrics.csv.

Writes results/<user>/core/scrambled.csv (model, lang, word set, n, top1, CI, p_perm, median rank) and
results/<user>/core/scrambled_words.csv (concept, scrambled spelling).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.compare import bootstrap_ci, correct_ranks, permutation_pvalue, similarity, topk_accuracy
from src.config import CORE_DIR, EMBEDDINGS_DIR, MODELS, N_BOOT, N_PERM, PHOTO_MANIFEST, SEED
from src.embed import load_encoder
from src.render import render_words
from src.textrate import scramble


def score(words_E: np.ndarray, photo_E: np.ndarray) -> dict:
    S = similarity(words_E, photo_E, centered=True)
    ranks = correct_ranks(S)
    lo, hi = bootstrap_ci(ranks == 1, N_BOOT, SEED)
    return {"n": len(ranks), "top1": topk_accuracy(S, 1), "ci_low": lo, "ci_high": hi,
            "chance_top1": 1 / len(ranks), "median_rank": float(np.median(ranks)),
            "p_perm": permutation_pvalue(S, N_PERM, SEED)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args()

    words = [c["word"] for c in json.loads(PHOTO_MANIFEST.read_text())["concepts"]]
    scrambled = [scramble(w, seed=SEED) for w in words]
    images = render_words(scrambled, "en")

    rows = []
    for key in args.models:
        with np.load(EMBEDDINGS_DIR / f"core_{key}.npz") as z:
            if list(z["words"]) != words:
                raise ValueError(f"core_{key}.npz holds other concepts; rerun scripts.run_core")
            photo, en = z["photo"], z["en"]
        enc = load_encoder(key)
        scr = enc(images)
        del enc
        for lang, E in (("en", en), ("en_scr", scr)):
            rows.append({"model": key, "lang": lang, "against": "photo", "variant": "centered", **score(E, photo)})
        print(key, {r["lang"]: round(r["top1"], 4) for r in rows if r["model"] == key})

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CORE_DIR / "scrambled.csv", index=False, float_format="%.4f")
    pd.DataFrame({"word": words, "scrambled": scrambled}).to_csv(CORE_DIR / "scrambled_words.csv", index=False)
    print(f"wrote {CORE_DIR / 'scrambled.csv'}")


if __name__ == "__main__":
    main()
