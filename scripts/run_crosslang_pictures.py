"""Image generator, family 3 of SPEC section X: along the picture path (DINOv3-H word embedding -> ridge
bridge -> Stable unCLIP), are the 7 language versions of a concept close to each other at each step?

    python -m scripts.run_crosslang_pictures --stage bridge   # stages dino and bridge: numpy only, seconds
    python -m scripts.run_crosslang_pictures --stage picture --smoke   # 3 concepts, en and photo; writes no CSV
    python -m scripts.run_crosslang_pictures --stage picture  # draw 400 pictures (~80 min), re-encode, label

Pipeline exactly as scripts/nn_decode.py (ADR-XL06); scoring only through src.crosslang (ADR-XL02):

    dino     the direction handed to the bridge. Word: DINOv3-H word-image embedding minus the mean of its
             language's 50 words. Photo: mean photo embedding minus the bridge's photo mean b["mx"].
    bridge   generate.to_decoder_space(direction, b): the 768-d CLIP ViT-L/14 image vector the decoder is
             given, before drawing. b = generate.fit_bridge on the cached bridge photos (no new training).
    picture  (C08, ADR-XL07 confirmed in ADR-XL15) each direction drawn by unCLIP exactly as nn_decode
             draws it (nn_decode.draw_missing, one seed, 20 steps, 512 px), then re-encoded by the decoder's
             own CLIP ViT-L/14 image encoder (generate.decoder_embed). ConvNeXt-Tiny labels each picture
             among the 50 tested classes (nn_decode.label_pictures); label agreement via agreement_rows.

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
results/<user>/embeddings/crosslang_bridge_dinov3_h.npz (words, bridge__<lang>, bridge__photo).
--stage picture scores only the picture stage (the dino and bridge rows already in the CSVs are kept) and
also writes crosslang_picture_labels.csv, crosslang_label_agreement.csv and the contact sheet
crosslang_pictures_dinov3_h.jpg (decoded pictures only; green frame = labelled as its own concept).
Not committed (ADR-XL08/XL16): the single PNGs in results/<user>/core/generated/dinov3_h/nn_decode/
(reused on reruns, the same cache as scripts/nn_decode.py; never run both at once) and the re-encodings
results/<user>/embeddings/crosslang_pictures_dinov3_h.npz (gitignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from scripts.generate import bridge_data, contact_sheet, decoder_embed, fit_bridge, load_decoder, to_decoder_space
from scripts.nn_decode import draw_missing, label_pictures, load_core, picture_path
from scripts.run_crosslang_embed import LOOKALIKE_COLUMNS, merge_rows
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST, ROOT
from src.crosslang import (AGREEMENT_COLUMNS, CLEAN_PAIRS, COLUMNS, LANGS, LOOKALIKE_PAIRS, agreement_rows,
                           lookalike_rows, pair_rows, plot_heatmap)

MODEL = "dinov3_h"
OUTPUT, ROUTE, READOUT = "picture", "pixels", ""
STAGES = ("dino", "bridge", "picture")  # path order; C08 adds the picture source
BRIDGE_CACHE = EMBEDDINGS_DIR / f"bridge_{MODEL}.npz"
BRIDGE_NPZ = EMBEDDINGS_DIR / f"crosslang_bridge_{MODEL}.npz"
CSV = CORE_DIR / "crosslang_pictures.csv"
LOOKALIKE_CSV = CORE_DIR / "crosslang_pictures_lookalike.csv"
HEATMAP_DIR = CORE_DIR / "crosslang"
PICTURE_ROOT = CORE_DIR / "generated" / MODEL / "nn_decode"  # nn_decode's cache (Uffe's layout)
PICTURE_NPZ = EMBEDDINGS_DIR / f"crosslang_pictures_{MODEL}.npz"
LABELS_CSV = CORE_DIR / "crosslang_picture_labels.csv"
LABEL_AGREEMENT_CSV = CORE_DIR / "crosslang_label_agreement.csv"
SHEET = CORE_DIR / f"crosslang_pictures_{MODEL}.jpg"
CONDS = ("photo", *LANGS)
PILOT_CONDS = ("photo", "en", "es", "ru", "zh")  # the 40 pilot JPEGs, generated/dinov3_h/<cond>/<word>.jpg
DRAW_ARGS = argparse.Namespace(redraw=False, steps=20, size=512)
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


def picture_todo(dino: tuple[dict[str, np.ndarray], np.ndarray], words: list[str], conds,
                 n: int) -> list[tuple[str, str, np.ndarray]]:
    """(cond, word, direction) for the first n concepts: the stage-dino directions, which draw_missing sends
    through the bridge (to_decoder_space), so the decoder gets exactly the bridge-stage vectors."""
    E, photo = dino
    return [(c, words[i], (photo if c == "photo" else E[c])[i]) for c in conds for i in range(n)]


def pilot_jpegs(words: list[str]) -> list[tuple[str, str, object]]:
    """(cond, word, path) of the pilot JPEGs on disk, looked up in every results folder."""
    out = []
    for c in PILOT_CONDS:
        for w in words:
            found = sorted((ROOT / "results").glob(f"*/core/generated/{MODEL}/{c}/{w}.jpg"))
            if found:
                out.append((c, w, found[0]))
    return out


def encode(paths, device: str) -> np.ndarray:
    """The decoder's own CLIP ViT-L/14 image embedding of each picture: (N, 768)."""
    from PIL import Image

    pipe = load_decoder(device)
    try:
        return decoder_embed(pipe, np.stack([np.asarray(Image.open(p).convert("RGB").resize((512, 512)))
                                             for p in paths]))
    finally:
        del pipe


def picture_stage(dino, words: list[str], tested: np.ndarray, bridge: dict, smoke: bool):
    """Draw what is missing, re-encode, label. Returns (stage tuple, labels table, agreement table)."""
    from src.embed import pick_device

    device = pick_device()
    n, conds = (3, ("photo", "en")) if smoke else (len(words), CONDS)
    todo = picture_todo(dino, words, conds, n)
    cached = sum(picture_path(PICTURE_ROOT, c, w).exists() for c, w, _ in todo)
    t0 = time.time()
    draw_missing(todo, PICTURE_ROOT, DRAW_ARGS, bridge, device)
    print(f"pictures: {len(todo)} needed, {cached} reused, {len(todo) - cached} drawn in {time.time() - t0:.0f} s",
          flush=True)
    paths = [picture_path(PICTURE_ROOT, c, w) for c, w, _ in todo]
    pilots = [] if smoke else pilot_jpegs(words)
    R = encode(paths + [p for _, _, p in pilots], device)
    R, P = R[:len(paths)], R[len(paths):]
    if pilots:  # sanity check, not data: pilot JPEG vs the new PNG of the same (cond, word)
        idx = {(c, w): i for i, (c, w, _) in enumerate(todo)}
        a = np.stack([R[idx[(c, w)]] for c, w, _ in pilots])
        cos = (a * P).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(P, axis=1)
        print(f"pilot JPEG vs new PNG re-encodings ({len(pilots)}): cosine min {cos.min():.3f}, "
              f"mean {cos.mean():.3f} (expected above 0.9)", flush=True)
    vec = {c: R[i * n:(i + 1) * n] for i, c in enumerate(conds)}
    lab = label_pictures(paths, tested, device)  # label among all 50 tested classes, also in --smoke
    labels = pd.DataFrame({"cond": [c for c, _, _ in todo], "word": [w for _, w, _ in todo],
                           "picture": [str(p.relative_to(CORE_DIR)) for p in paths]})
    concept = np.tile(np.arange(n), len(conds))
    labels["label50"] = lab["label50"].to_numpy()
    labels["decoded_as"] = [words[i] for i in labels.label50]
    labels["correct"] = labels.label50.to_numpy() == concept
    labels["imagenet_top1"] = lab["imagenet_top1"].to_numpy()
    langs = [c for c in conds if c != "photo"]
    by = {c: labels[labels.cond == c] for c in conds}
    agree = pd.DataFrame(agreement_rows({c: by[c].label50.to_numpy() for c in langs},
                                        {c: by[c].correct.to_numpy() for c in langs}),
                         columns=list(AGREEMENT_COLUMNS))
    stage = ({c: vec[c] for c in langs}, vec["photo"])
    if not smoke:
        np.savez(PICTURE_NPZ, words=np.array(words), **{f"picture__{c}": vec[c] for c in conds})
        from PIL import Image

        columns = {c: [Image.open(p) for p in paths[i * n:(i + 1) * n]] for i, c in enumerate(conds)}
        contact_sheet(words, columns, {c: by[c].correct.to_numpy() for c in conds}).save(SHEET, quality=85)
    return stage, labels, agree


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
    ap.add_argument("--stage", choices=["bridge", "picture"], default="bridge",
                    help="bridge = stages dino and bridge (seconds); picture = draw, re-encode and label (C08)")
    ap.add_argument("--smoke", action="store_true",
                    help="with --stage picture: 3 concepts, en and photo only, into the same cache; no CSV")
    args = ap.parse_args()
    if args.smoke and args.stage != "picture":
        sys.exit("--smoke goes with --stage picture")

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
    else:  # score only the picture stage; merge_rows keeps the dino and bridge rows already in the CSVs
        picture, labels, agree = picture_stage(stages["dino"], words, tested, bridge, args.smoke)
        stages = {"picture": picture}
        per = labels.groupby("cond", sort=False).correct.mean().round(2).to_dict()
        print(f"labels correct per condition: {per}; distinct labels per condition: "
              f"{labels.groupby('cond', sort=False).label50.nunique().to_dict()}", flush=True)
        print(agree[["lang_a", "lang_b", "same", "chance_same", "both_correct"]].round(2).to_string(index=False))
        if args.smoke:
            E, photo = picture
            print(f"re-encodings: en {E['en'].shape}, photo {photo.shape}, all finite "
                  f"{bool(np.isfinite(E['en']).all() and np.isfinite(photo).all())}")
            print("smoke test passed; pictures cached, no CSV written")
            return
        labels.to_csv(LABELS_CSV, index=False)
        agree.to_csv(LABEL_AGREEMENT_CSV, index=False)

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
