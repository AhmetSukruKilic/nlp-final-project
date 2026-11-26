"""Qwen bridge, C12 (ADR-XL17): feed Qwen's own layer-36 vector to the picture decoder, so one vector goes to
two decoders (Qwen's output head for text, C06; Stable unCLIP for pictures, here). Are the 7 language
versions of a concept close to each other along this path?

    python -m scripts.run_crosslang_qwen_pictures --stage photos --smoke   # 16 photos: shapes, alignment; no file
    python -m scripts.run_crosslang_qwen_pictures --stage photos    # Qwen states of the 4,750 bridge photos (~25 min)
    python -m scripts.run_crosslang_qwen_pictures --stage bridge    # fit the ridge map, stages LM and bridge (seconds)
    python -m scripts.run_crosslang_qwen_pictures --stage picture --smoke  # 3 concepts, photo and en; no CSV
    python -m scripts.run_crosslang_qwen_pictures --stage picture   # draw 400 pictures (~80 min), re-encode, label

Run the stages one after the other, never beside another Qwen or unCLIP job.

    photos   Qwen2.5-VL-3B LM states (Part V template, filler ".", read-out last, layers 35 and 36) of the
             same 4,750 photos of the 950 untested classes that bridge_dinov3_h.npz holds, in the same
             order (generate.bridge_data). Checked: the decoder's re-encoding of the first 8 photos must
             match y[:8] of that file (cosine > 0.999), else it stops.
    LM       the raw layer-36 word-image states (last__pixels_<lang>[:, 36] of qwen_states_qwen25_vl_3b.npz);
             these rows must equal C04's LM rows at layer 36 (route pixels, read-out last), and the script
             stops before writing if they do not.
    bridge   generate.to_decoder_space(direction, b), b = generate.fit_bridge(x36, y): the 768-d CLIP
             ViT-L/14 image vector the decoder is given. Word direction = state minus its language's mean
             over the 50 words; photo direction = last__photo[:, 36] minus the bridge photo mean b["mx"].
             The ridge map is the only thing fitted (photos of untested classes only).
    picture  each direction drawn by unCLIP exactly as C08 draws (nn_decode.draw_missing, one seed, 20 steps,
             512 px), re-encoded by the decoder's CLIP ViT-L/14 (generate.decoder_embed), labelled by
             ConvNeXt-Tiny among the 50 tested classes (nn_decode.label_pictures).

Every stage gives 42 ordered language-pair rows plus 7 rows lang_b = photo, all tagged output picture,
model qwen25_vl_3b, route pixels, read-out last, layer 36. Rows of stages not scored in a run are kept
(run_crosslang_embed.merge_rows).

Writes results/<user>/core/crosslang_qwen_pictures.csv (columns src.crosslang.COLUMNS) and
crosslang_qwen_pictures_lookalike.csv (run_crosslang_embed.LOOKALIKE_COLUMNS). --stage picture also writes
crosslang_qwen_picture_labels.csv (C08's columns), crosslang_qwen_label_agreement.csv,
crosslang/heatmap_picture_qwen25_vl_3b_pixels_picture_L36.png and the contact sheet
crosslang_qwen_pictures.jpg (green frame = labelled as its own concept). These are committed.
Not committed: results/<user>/embeddings/qwen_bridge_photos_qwen25_vl_3b.npz (x35, x36, n),
results/<user>/embeddings/crosslang_qwen_pictures_qwen25_vl_3b.npz (bridge vectors and re-encodings), both
gitignored, and the PNGs in results/<user>/core/generated/qwen25_vl_3b/nn_decode/<cond>/<word>.png (reused on
reruns; C08's cache is not touched).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time

import numpy as np
import pandas as pd

from scripts.generate import contact_sheet, decoder_embed, fit_bridge, load_decoder, to_decoder_space
from scripts.nn_decode import draw_missing, label_pictures, picture_path
from scripts.run_crosslang_embed import LOOKALIKE_COLUMNS, merge_rows
from scripts.run_crosslang_pictures import (CONDS, DRAW_ARGS, concepts, encode, language_words, picture_todo,
                                            summary)
from src.config import CORE_DIR, EMBEDDINGS_DIR
from src.crosslang import AGREEMENT_COLUMNS, COLUMNS, LANGS, agreement_rows, lookalike_rows, pair_rows, plot_heatmap

MODEL = "qwen25_vl_3b"
OUTPUT, ROUTE, READOUT, LAYER = "picture", "pixels", "last", 36
STAGES = ("LM", "bridge", "picture")  # path order
PER_CLASS = 5  # generate.TRAIN_PER_CLASS: the bridge photos per untested class
CHUNK = 250  # photos per lm_states call, to bound memory
BRIDGE_CACHE = EMBEDDINGS_DIR / "bridge_dinov3_h.npz"  # y: the decoder's CLIP embedding of the bridge photos
QWEN_NPZ = EMBEDDINGS_DIR / f"qwen_states_{MODEL}.npz"  # C11
PHOTOS_NPZ = EMBEDDINGS_DIR / f"qwen_bridge_photos_{MODEL}.npz"
PICTURE_NPZ = EMBEDDINGS_DIR / f"crosslang_qwen_pictures_{MODEL}.npz"
CSV = CORE_DIR / "crosslang_qwen_pictures.csv"
LOOKALIKE_CSV = CORE_DIR / "crosslang_qwen_pictures_lookalike.csv"
LABELS_CSV = CORE_DIR / "crosslang_qwen_picture_labels.csv"
LABEL_AGREEMENT_CSV = CORE_DIR / "crosslang_qwen_label_agreement.csv"
C04_CSV = CORE_DIR / "crosslang_embeddings.csv"
HEATMAP = CORE_DIR / "crosslang" / f"heatmap_{OUTPUT}_{MODEL}_{ROUTE}_picture_L{LAYER}.png"
SHEET = CORE_DIR / "crosslang_qwen_pictures.jpg"
PICTURE_ROOT = CORE_DIR / "generated" / MODEL / "nn_decode"
ALIGN_N, ALIGN_MIN = 8, 0.999


def untested_classes(tested) -> list[int]:
    """The 950 ImageNet classes the bridge is fitted on, in generate.bridge_data's order."""
    tested = {int(i) for i in tested}
    return [i for i in range(1000) if i not in tested]


def read_bridge_photos(untested: list[int], n: int | None = None) -> np.ndarray:
    """The bridge photos, concatenated in untested order: row k = row k of bridge_dinov3_h.npz. With n, only
    the first n (read from the first classes only; read_photos picks each class's photos on its own)."""
    from scripts.seed_check import read_photos

    classes = untested if n is None else untested[:-(-n // PER_CLASS)]
    photos = read_photos(classes, PER_CLASS)
    images = np.concatenate([photos[c] for c in classes])
    return images if n is None else images[:n]


def word_directions(words: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each language's word states minus that language's mean over its words."""
    return {lang: X - X.mean(axis=0) for lang, X in words.items()}


def photo_direction(photo: np.ndarray, bridge: dict) -> np.ndarray:
    """The concept's photo state minus the bridge photo mean, as the photo ceiling of C08."""
    return photo - bridge["mx"]


def lm_and_bridge(words: dict[str, np.ndarray], photo: np.ndarray, bridge: dict) -> dict:
    """Stage -> (language -> (50, D) word vectors, (50, D) photo vectors) for stages LM and bridge, plus
    the key "directions": the vectors draw_missing sends through the bridge."""
    E, P = word_directions(words), photo_direction(photo, bridge)
    return {"LM": (words, photo),
            "bridge": ({lang: to_decoder_space(v, bridge) for lang, v in E.items()}, to_decoder_space(P, bridge)),
            "directions": (E, P)}


def score(stages: dict, words: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tidy rows (COLUMNS) and look-alike rows for every stage present, in path order, all at layer 36."""
    rows, like = [], []
    tags = {"output": OUTPUT, "model": MODEL, "route": ROUTE, "readout": READOUT}
    for stage in (s for s in STAGES if s in stages):
        E, photo = stages[stage]
        rows += [{**tags, "stage": stage, **r, "layer": LAYER} for r in pair_rows(E, against=photo)]
        like += [{**tags, "stage": stage, "layer": LAYER, **r} for r in lookalike_rows(E, words)]
    df = pd.DataFrame(rows)[list(COLUMNS)]
    lk = pd.DataFrame(like, columns=list(LOOKALIKE_COLUMNS))
    if like and list(like[0]) != list(LOOKALIKE_COLUMNS):
        raise ValueError(f"look-alike keys {list(like[0])} differ from {LOOKALIKE_COLUMNS}")
    df["layer"] = df["layer"].astype("Int64")
    lk["layer"] = lk["layer"].astype("Int64")
    return df, lk


def c04_gap(lm: pd.DataFrame, c04: pd.DataFrame) -> tuple[int, float]:
    """Matched rows and max |top1 difference| between our LM language-pair rows and C04's layer-36 rows."""
    ref = c04[(c04.model == MODEL) & (c04.stage == "LM") & (c04.route == ROUTE) & (c04.readout == READOUT)
              & (c04.layer == LAYER)]
    m = lm[lm.lang_b != "photo"].merge(ref, on=["lang_a", "lang_b"], suffixes=("", "_c04"))
    return len(m), float((m.top1 - m.top1_c04).abs().max()) if len(m) else float("nan")


def load_word_states(words: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Layer-36 read-out last of the word images (language -> (50, 2048)) and of the photos (50, 2048)."""
    z = np.load(QWEN_NPZ)
    if list(z["words"]) != words:
        raise ValueError(f"{QWEN_NPZ} does not match the photo manifest; rerun scripts.run_qwen_states")
    return ({lang: z[f"last__pixels_{lang}"][:, LAYER] for lang in LANGS}, z["last__photo"][:, LAYER])


def load_bridge(verbose: bool = True) -> dict:
    """fit_bridge on the cached Qwen photo states (layer 36) and the decoder targets y."""
    for path, how in ((BRIDGE_CACHE, "built by scripts.generate.bridge_data"),
                      (PHOTOS_NPZ, "run --stage photos first")):
        if not path.exists():
            sys.exit(f"{path} missing ({how}). Nothing written.")
    y = np.load(BRIDGE_CACHE)["y"]
    x = np.load(PHOTOS_NPZ)
    if int(x["n"]) != len(y) or len(x["x36"]) != len(y):
        raise ValueError(f"{PHOTOS_NPZ} has {len(x['x36'])} photos, bridge_dinov3_h.npz {len(y)}")
    b = fit_bridge(x["x36"], y)
    if verbose:
        b35 = fit_bridge(x["x35"], y)
        print(f"bridge on {len(y)} photos: layer 36 lambda {b['lambda']}, held-out cosine "
              f"{b['heldout_cosine']:.4f}; layer 35 lambda {b35['lambda']}, held-out cosine "
              f"{b35['heldout_cosine']:.4f} (DINOv3-H: 0.616)", flush=True)
    return b


def free_memory() -> None:
    import torch

    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def photos_stage(smoke: bool) -> None:
    from src.embed import pick_device
    from src.qwen_states import lm_states
    from src.vlm import FILLER, VLM

    if not BRIDGE_CACHE.exists():
        sys.exit(f"{BRIDGE_CACHE} missing; it holds the decoder targets y and the photo order. Nothing written.")
    y = np.load(BRIDGE_CACHE)["y"]
    _, tested = concepts()
    untested = untested_classes(tested)
    t0 = time.time()
    images = read_bridge_photos(untested, 16 if smoke else None)
    if not smoke and len(images) != len(y):
        raise ValueError(f"{len(images)} photos read, bridge_dinov3_h.npz has {len(y)}")
    print(f"read {len(images)} photos of {len(untested)} untested classes: {time.time() - t0:.0f} s", flush=True)

    vlm = VLM()
    print(f"loaded Qwen on {vlm.device}: {time.time() - t0:.0f} s", flush=True)
    x35, x36 = [], []
    t1 = time.time()
    for start in range(0, len(images), CHUNK):
        part = images[start:start + CHUNK]
        last = lm_states(vlm, part, [FILLER] * len(part))["last"]
        x35.append(last[:, 35].astype(np.float32))
        x36.append(last[:, 36].astype(np.float32))
        del last
        done = start + len(part)
        print(f"  {done}/{len(images)} photos, {(time.time() - t1) / done:.2f} s each", flush=True)
    x35, x36 = np.concatenate(x35), np.concatenate(x36)
    del vlm
    free_memory()
    print(f"x35 {x35.shape}, x36 {x36.shape}, all finite {bool(np.isfinite(x35).all() and np.isfinite(x36).all())}",
          flush=True)

    pipe = load_decoder(pick_device())  # alignment: our photo k must be the photo behind y[k]
    try:
        r = decoder_embed(pipe, images[:ALIGN_N])
    finally:
        del pipe
        free_memory()
    ref = y[:ALIGN_N]
    cos = (r * ref).sum(1) / np.linalg.norm(r, axis=1) / np.linalg.norm(ref, axis=1)
    print(f"alignment with bridge_dinov3_h.npz y[:{ALIGN_N}]: cosine min {cos.min():.5f}", flush=True)
    if cos.min() <= ALIGN_MIN:
        raise RuntimeError(f"photo order differs from bridge_dinov3_h.npz (cosines {np.round(cos, 4)}); "
                           "nothing written")
    if smoke:
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PHOTOS_NPZ, x35=x35, x36=x36, n=np.array(len(x36)))
    print(f"wrote {PHOTOS_NPZ} in {time.time() - t0:.0f} s", flush=True)


def picture_stage(directions, words: list[str], tested: np.ndarray, bridge: dict, smoke: bool):
    """Draw what is missing into the Qwen cache, re-encode, label. Returns (stage tuple, labels, agreement,
    re-encodings by condition)."""
    from PIL import Image

    from src.embed import pick_device

    device = pick_device()
    n, conds = (3, ("photo", "en")) if smoke else (len(words), CONDS)
    todo = picture_todo(directions, words, conds, n)
    cached = sum(picture_path(PICTURE_ROOT, c, w).exists() for c, w, _ in todo)
    t0 = time.time()
    draw_missing(todo, PICTURE_ROOT, DRAW_ARGS, bridge, device)
    print(f"pictures: {len(todo)} needed, {cached} reused, {len(todo) - cached} drawn in {time.time() - t0:.0f} s",
          flush=True)
    paths = [picture_path(PICTURE_ROOT, c, w) for c, w, _ in todo]
    R = encode(paths, device)
    vec = {c: R[i * n:(i + 1) * n] for i, c in enumerate(conds)}
    lab = label_pictures(paths, tested, device)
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
    if not smoke:
        columns = {c: [Image.open(p) for p in paths[i * n:(i + 1) * n]] for i, c in enumerate(conds)}
        contact_sheet(words, columns, {c: by[c].correct.to_numpy() for c in conds}).save(SHEET, quality=85)
    return ({c: vec[c] for c in langs}, vec["photo"]), labels, agree, vec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["photos", "bridge", "picture"], required=True,
                    help="photos = Qwen states of the bridge photos; bridge = fit, stages LM and bridge; "
                         "picture = draw, re-encode and label")
    ap.add_argument("--smoke", action="store_true",
                    help="photos: 16 photos, nothing written; picture: 3 concepts, photo and en, no CSV")
    args = ap.parse_args()
    if args.smoke and args.stage == "bridge":
        sys.exit("--smoke goes with --stage photos or picture")
    if args.stage == "photos":
        photos_stage(args.smoke)
        return

    words, tested = concepts()
    word_states, photo_states = load_word_states(words)
    bridge = load_bridge(verbose=args.stage == "bridge")
    stages = lm_and_bridge(word_states, photo_states, bridge)
    directions = stages.pop("directions")
    if args.stage == "bridge":
        new, like = score(stages, language_words(words))
        n, gap = c04_gap(new[new.stage == "LM"], pd.read_csv(C04_CSV))
        print(f"LM rows vs C04 layer-36 rows: {n} matched, max |top1 diff| {gap:.2e}", flush=True)
        if n != 42 or gap > 1e-9:
            sys.exit("LM rows differ from C04's; nothing written")
    else:  # score only the picture stage; merge_rows keeps the LM and bridge rows already in the CSVs
        picture, labels, agree, vec = picture_stage(directions, words, tested, bridge, args.smoke)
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
        E, P = stages["bridge"]
        np.savez(PICTURE_NPZ, words=np.array(words), bridge__photo=P, **{f"bridge__{lang}": E[lang] for lang in LANGS},
                 **{f"picture__{c}": vec[c] for c in vec})
        labels.to_csv(LABELS_CSV, index=False)
        agree.to_csv(LABEL_AGREEMENT_CSV, index=False)
        new, like = score({"picture": picture}, language_words(words))
        plot_heatmap(new, f"Qwen bridge, {MODEL} layer {LAYER}, stage picture: decoded picture, re-encoded by "
                          "the decoder's CLIP ViT-L/14", HEATMAP)

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    df = merge_rows(CSV, new, COLUMNS)
    like = merge_rows(LOOKALIKE_CSV, like, LOOKALIKE_COLUMNS)
    df.to_csv(CSV, index=False)
    like.to_csv(LOOKALIKE_CSV, index=False)
    summary(df)
    print(f"wrote {CSV.name} ({len(df)} rows), {LOOKALIKE_CSV.name} ({len(like)} rows)"
          + (f", {HEATMAP.name}, {SHEET.name}, {LABELS_CSV.name}, {LABEL_AGREEMENT_CSV.name}"
             if args.stage == "picture" else ""), flush=True)


if __name__ == "__main__":
    main()
