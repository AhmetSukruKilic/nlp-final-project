"""Image generator, family 3 of SPEC section X: along the picture path (DINOv3-H word embedding -> ridge
bridge -> Stable unCLIP), are the 7 language versions of a concept close to each other at each step?

    python -m scripts.run_crosslang_pictures --stage bridge   # stages dino and bridge: numpy only, seconds

Pipeline exactly as scripts/nn_decode.py (ADR-XL06); scoring only through src.crosslang (ADR-XL02):

    dino     the direction handed to the bridge. Word: DINOv3-H word-image embedding minus the mean of its
             language's 50 words. Photo: mean photo embedding minus the bridge's photo mean b["mx"].
    bridge   generate.to_decoder_space(direction, b): the 768-d CLIP ViT-L/14 image vector the decoder is
             given, before drawing. b = generate.fit_bridge on the cached bridge photos (no new training).
    picture  (C08, pending the owner's go-ahead, ADR-XL07) the decoder's re-encoding of each drawn picture.

Every stage gives 42 ordered language-pair rows plus 7 rows `lang_b = photo` (each language's words
against the photo directions, one direction). Each run rescores every stage whose input exists; the
CSVs keep the rows of stages not scored in this run (run_crosslang_embed.merge_rows), so a run without
C08's picture npz does not delete the picture rows. Needs results/<user>/embeddings/core_dinov3_h.npz
(python -m scripts.run_core) and the bridge cache results/<user>/embeddings/bridge_dinov3_h.npz; without
the cache it stops, because generate.bridge_data would download the decoder and ImageNet photos to
rebuild it. Loads no model.

Writes results/<user>/core/crosslang_pictures.csv (columns src.crosslang.COLUMNS),
crosslang_pictures_lookalike.csv (en-es, en-fr, es-fr, ja-zh split by spelling, ADR-XL03; the columns
of C03's crosslang_embeddings_lookalike.csv, scripts.run_crosslang_embed.LOOKALIKE_COLUMNS),
crosslang/heatmap_picture_dinov3_h_pixels_<stage>.png, and (gitignored)
results/<user>/embeddings/crosslang_bridge_dinov3_h.npz (words, bridge__<lang>, bridge__photo), which
C08 draws.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from scripts.generate import bridge_data, fit_bridge, to_decoder_space
from scripts.nn_decode import load_core
from scripts.run_crosslang_embed import LOOKALIKE_COLUMNS, merge_rows
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST
from src.crosslang import CLEAN_PAIRS, COLUMNS, LANGS, LOOKALIKE_PAIRS, lookalike_rows, pair_rows, plot_heatmap

MODEL = "dinov3_h"
OUTPUT, ROUTE, READOUT = "picture", "pixels", ""
STAGES = ("dino", "bridge", "picture")  # path order; C08 adds the picture source
BRIDGE_CACHE = EMBEDDINGS_DIR / f"bridge_{MODEL}.npz"
BRIDGE_NPZ = EMBEDDINGS_DIR / f"crosslang_bridge_{MODEL}.npz"
CSV = CORE_DIR / "crosslang_pictures.csv"
LOOKALIKE_CSV = CORE_DIR / "crosslang_pictures_lookalike.csv"
HEATMAP_DIR = CORE_DIR / "crosslang"
STAGE_TEXT = {
    "dino": "DINOv3-H word image minus its language mean",
    "bridge": "after the ridge bridge (CLIP ViT-L/14 image space, the decoder's input)",
    "picture": "decoded picture, re-encoded by the decoder's CLIP ViT-L/14",
}
LATIN_PAIRS = LOOKALIKE_PAIRS[:3]  # en-es, en-fr, es-fr (ADR-XL10)


def concepts() -> tuple[list[str], np.ndarray]:
    """Manifest order: the English words and their ImageNet class indices (the 50 tested classes)."""
    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    return words, np.array([c["imagenet_index"] for c in manifest["concepts"]])


def language_words(words: list[str]) -> dict[str, list[str]]:
    """Each language's word for the 50 concepts, in concept order (for the look-alike split)."""
    out = {}
    for lang in LANGS:
        trans = load_translations(lang)
        out[lang] = [trans[w] for w in words]
    return out


def directions(core: dict, bridge: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Exactly nn_decode.main: word = embedding minus its language's mean; photo = mean photo minus b["mx"]."""
    words = {lang: core[lang] - core[lang].mean(axis=0) for lang in LANGS}
    return words, core["photo"] - bridge["mx"]


def dino_and_bridge(core: dict, bridge: dict) -> dict[str, tuple[dict[str, np.ndarray], np.ndarray]]:
    """Stage -> (language -> (50, D) word vectors, (50, D) photo vectors) for the stages dino and bridge."""
    E, photo = directions(core, bridge)
    bridged = {lang: to_decoder_space(v, bridge) for lang, v in E.items()}
    return {"dino": (E, photo), "bridge": (bridged, to_decoder_space(photo, bridge))}


def save_bridge(words: list[str], stage: tuple[dict[str, np.ndarray], np.ndarray]) -> None:
    E, photo = stage
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(BRIDGE_NPZ, words=np.array(words), bridge__photo=photo,
             **{f"bridge__{lang}": E[lang] for lang in LANGS})


def score(stages: dict, words: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tidy rows (COLUMNS) and look-alike rows for every stage present, in path order."""
    rows, like = [], []
    tags = {"output": OUTPUT, "model": MODEL, "route": ROUTE, "readout": READOUT}
    for stage in (s for s in STAGES if s in stages):
        E, photo = stages[stage]
        rows += [{**tags, "stage": stage, **r} for r in pair_rows(E, against=photo)]
        like += [{**tags, "stage": stage, "layer": None, **r} for r in lookalike_rows(E, words)]
    if like and list(like[0]) != list(LOOKALIKE_COLUMNS):  # same file layout as C03's, nothing dropped
        raise ValueError(f"look-alike keys {list(like[0])} differ from {LOOKALIKE_COLUMNS}")
    df = pd.DataFrame(rows)
    return df[list(COLUMNS)], pd.DataFrame(like, columns=list(LOOKALIKE_COLUMNS))


def group_mean(df: pd.DataFrame, pairs) -> float:
    """Mean top1 over both directions of the given language pairs."""
    keys = {frozenset(p) for p in pairs}
    return float(df[[frozenset(ab) in keys for ab in zip(df.lang_a, df.lang_b)]].top1.mean())


def summary(df: pd.DataFrame) -> None:
    for stage, g in df.groupby("stage", sort=False):
        langs = g[g.lang_b != "photo"]
        photo = g[g.lang_b == "photo"].set_index("lang_a").top1
        print(f"{stage:>7}: mean top1 all {langs.top1.mean():.3f}, clean {group_mean(langs, CLEAN_PAIRS):.3f}, "
              f"Latin {group_mean(langs, LATIN_PAIRS):.3f}; vs photo "
              + " ".join(f"{lang} {photo[lang]:.2f}" for lang in LANGS), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["bridge"], default="bridge",
                    help="what to compute before scoring: bridge = stages dino and bridge (C08 adds picture)")
    args = ap.parse_args()

    if not BRIDGE_CACHE.exists():
        sys.exit(f"{BRIDGE_CACHE} missing. It is built by scripts.generate.bridge_data, which downloads the "
                 "decoder and ImageNet photos; ask the owner before running it. Nothing written.")
    words, tested = concepts()
    try:
        core = load_core(MODEL, words)
    except FileNotFoundError as e:
        sys.exit(f"{e}. Nothing written.")
    # With the cache present bridge_data only reads it: no model, no download.
    bridge = fit_bridge(**bridge_data(MODEL, set(tested.tolist()), device="cpu", force=False))
    print(f"bridge: lambda {bridge['lambda']}, held-out cosine {bridge['heldout_cosine']:.4f}", flush=True)
    stages = dino_and_bridge(core, bridge)
    if args.stage == "bridge":
        save_bridge(words, stages["bridge"])
        print(f"wrote {BRIDGE_NPZ}", flush=True)
    # C08: --stage picture draws and re-encodes, and a picture source adds stages["picture"] when its npz exists.

    new, like = score(stages, language_words(words))
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    df = merge_rows(CSV, new, COLUMNS)
    like = merge_rows(LOOKALIKE_CSV, like, LOOKALIKE_COLUMNS)
    df.to_csv(CSV, index=False)
    like.to_csv(LOOKALIKE_CSV, index=False)
    for stage, g in new.groupby("stage", sort=False):
        out = HEATMAP_DIR / f"heatmap_{OUTPUT}_{MODEL}_{ROUTE}_{stage}.png"
        plot_heatmap(g, f"Picture path, DINOv3-H, stage {stage}: {STAGE_TEXT[stage]}", out)
    summary(df)
    print(f"wrote {CSV.name} ({len(df)} rows), {LOOKALIKE_CSV.name} ({len(like)} rows), "
          f"{new.stage.nunique()} heatmaps in {HEATMAP_DIR}", flush=True)


if __name__ == "__main__":
    main()
