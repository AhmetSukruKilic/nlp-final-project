"""Gjølbye et al.'s word-class alignment on our reduced set (50 concepts, 50 classes, 20 photos each).

Word direction: mean over 12 backgrounds x 8 settings of f(word on background) - f(same, letters phase-scrambled),
rendered with the frozen legacy renderer; centered over the 50 words. Class direction: mean of the class's 20
photo embeddings (cached), centered over the 50 classes. Rank the 50 classes by cosine for each word.
Also scores the plain single black-on-white word image (cached) through the same code, as a check (0.70 / 0.90 / 0.04).

    python scripts/paper_protocol.py <repo> <dir_with_results/uffe0520/embeddings> <imagenette2-320 dir> <out_json> \
        [--models ...] [--limit-words N]

Run as a file (not -m): it loads the frozen legacy renderer as `src` first, then the current `src`.
Needs results/<user>/embeddings/photos_<model>.npz (scripts/nearest_photos.py), the Imagenette val photos listed in
legacy/data/backgrounds/manifest.json, and data/fonts. Set HF_HUB_OFFLINE=1 to make sure nothing is downloaded.
Run 2026-11-27 on Apple Silicon (MPS): about 24 minutes, almost all of it DINOv3-H.
Results: results/uffe0520/core/paper_protocol.json and paper_protocol.csv.

Differences from the paper (Gjolbye et al. 2026, Table 2): 12 backgrounds x 8 settings instead of 96 x 24;
50 class names and 50 candidate classes instead of 200 and 1,000; class mean over 20 photos; centering over
the 50 words and the 50 classes. Top-k here is among 50 (chance top-1 0.02, top-10 0.20), not among 1,000.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("cache", type=Path)
ap.add_argument("imagenette", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--models", nargs="+", default=["untrained_vitb", "clip_b16", "dinov3_h"])
ap.add_argument("--limit-words", type=int, default=0)
args = ap.parse_args()
REPO = args.repo.resolve()
FONTS = next(p for p in (REPO / "data" / "fonts", REPO.parents[2] / "data" / "fonts") if p.exists())

# 1. legacy renderer, loaded as `src` and then detached so the current `src` can be imported afterwards
sys.path.insert(0, str(REPO / "legacy"))
from src.config import COLOR_SCHEMES, FONT_SIZES, IMG_SIZE, RenderSetting  # noqa: E402  (legacy)
from src.render import _seed_for, render_control, render_word  # noqa: E402  (legacy)
sys.path.pop(0)
for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
    del sys.modules[k]
sys.path.insert(0, str(REPO))
from src.embed import load_encoder  # noqa: E402  (current)

SETTINGS = [RenderSetting(font_path=FONTS / f, font_size=size, fill=fill, stroke=stroke)
            for f in ("NotoSans-Regular.ttf", "NotoSerif-Regular.ttf") for size in FONT_SIZES["en"]
            for fill, stroke in COLOR_SCHEMES]  # legacy settings_for("en"): font > size > colour, 8 settings


def background(entry: dict) -> np.ndarray:
    img = Image.open(args.imagenette / entry["orig"]).convert("RGB")
    s = IMG_SIZE / min(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    l, t = (img.width - IMG_SIZE) // 2, (img.height - IMG_SIZE) // 2
    return np.asarray(img.crop((l, t, l + IMG_SIZE, t + IMG_SIZE)))


BGS = [background(e) for e in json.loads((REPO / "legacy/data/backgrounds/manifest.json").read_text())["files"]]
manifest = json.loads((REPO / "data/photos/manifest.json").read_text())
words = [c["word"] for c in manifest["concepts"]]
n_photos = [len(manifest["photos"][w]) for w in words]
if args.limit_words:
    words = words[:args.limit_words]


def pairs(word: str) -> tuple[np.ndarray, np.ndarray]:
    w, c = [], []
    for b, bg in enumerate(BGS):
        for k, s in enumerate(SETTINGS):
            seed = _seed_for("en", word, b, k)
            img, box = render_word(bg, word, s, seed)
            w.append(img), c.append(render_control(bg, img, box, seed))
    return np.stack(w), np.stack(c)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def scores(W: np.ndarray, C: np.ndarray) -> dict:
    """W: word directions (n,D), C: class directions (n,D), both already centered. Row i's right class is i."""
    S = unit(W) @ unit(C).T
    rank_w2c = 1 + (S > np.diag(S)[:, None]).sum(1)
    rank_c2w = 1 + (S > np.diag(S)[None, :]).sum(0)
    return {"n": len(W), "top1": float((rank_w2c <= 1).mean()), "top5": float((rank_w2c <= 5).mean()),
            "top10": float((rank_w2c <= 10).mean()), "median_rank": float(np.median(rank_w2c)),
            "matched_cos": float(np.diag(S).mean()), "c2w_top1": float((rank_c2w <= 1).mean()),
            "c2w_top10": float((rank_c2w <= 10).mean())}


results = {}
for m in args.models:
    t0 = time.time()
    z = np.load(args.cache / "results/uffe0520/embeddings" / f"photos_{m}.npz")
    P = z["photo"]
    starts = np.cumsum([0] + n_photos)
    means = np.stack([P[starts[i]:starts[i + 1]].mean(0) for i in range(len(n_photos))])[:len(words)]
    C = means - means.mean(0)
    plain = z["en"][:len(words)]
    enc = load_encoder(m)
    dirs = []
    for i, w in enumerate(words):
        wi, ci = pairs(w)
        dirs.append((enc(wi) - enc(ci)).mean(0))
        if i == 0:
            print(f"{m}: first word {time.time() - t0:.0f}s", flush=True)
    D = np.stack(dirs)
    results[m] = {"paper_protocol": scores(D - D.mean(0), C), "plain_single_image": scores(plain - plain.mean(0), C),
                  "versions_per_word": len(BGS) * len(SETTINGS), "seconds": round(time.time() - t0)}
    print(m, json.dumps(results[m]), flush=True)
    del enc
args.out.write_text(json.dumps(results, indent=1))
print("wrote", args.out)
