"""Core test: are different views of one concept close to each other in a vision model?

    <language> word image  <->  photos              (pairs named <lang>_photo; en_photo is the paper's test)
    <language> word image  <->  English word image  (pairs named <lang>_en)

    python -m scripts.run_core [--models dinov3_h clip_b16 untrained_vitb]
    python -m scripts.run_core --from-cache   # reuse results/<user>/embeddings/core_<model>.npz, no encoding

Needs data/photos (python -m scripts.fetch_photos) and data/fonts (bash scripts/setup.sh).
Writes results/<user>/core/: metrics.csv, ranks.csv, spelling.csv, heatmap_<model>.png, words.png,
site_data.json.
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

from src.compare import bootstrap_ci, correct_ranks, match_gap, permutation_pvalue, similarity, topk_accuracy
from src.concepts import load_translations
from src.config import (CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, MODELS, N_BOOT, N_PERM, PHOTO_MANIFEST, PHOTOS_DIR,
                        SCRIPTS, SEED)
from src.embed import load_encoder
from src.render import render_words
from src.spelling import spelling_similarity

LANGS = tuple(LANG_NAMES)
# (query set, candidate set): each query is ranked against all candidates; the match is the same concept.
PAIRS = tuple((lang, "photo") for lang in LANGS) + tuple((lang, "en") for lang in LANGS if lang != "en")
COGNATE = 0.5  # spelling similarity to the English name at or above this counts as "looks like English"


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


def plot_heatmaps(model: str, sims: dict[str, np.ndarray], out_path) -> None:
    """One panel per language: its word images (rows) against the photo means (columns)."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, lang in zip(axes.ravel(), LANGS):
        S = sims[f"{lang}_photo"]
        lim = np.abs(S).max()
        ax.imshow(S, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"{LANG_NAMES[lang]}: rank 1 for {topk_accuracy(S, 1):.0%}", fontsize=11)
    fig.suptitle(f"{model}: word images (rows) against photo means (columns), centered cosine", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--from-cache", action="store_true", help="reuse saved embeddings instead of running the models")
    args = ap.parse_args()
    t0 = time.time()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts = manifest["concepts"]
    words = [c["word"] for c in concepts]
    labels = {}
    for lang in LANGS:
        tr = load_translations(lang)
        missing = [w for w in words if not tr.get(w)]
        if missing:
            raise ValueError(f"no {LANG_NAMES[lang]} word in data/translations.tsv for: {', '.join(missing)}")
        labels[lang] = [tr[w] for w in words]
    n = len(words)
    photos = None if args.from_cache else load_photos(manifest)
    n_photos = sum(len(v) for v in manifest["photos"].values())
    word_images = {lang: render_words(labels[lang], lang) for lang in LANGS}

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([tile(word_images[lang]) for lang in LANGS])).save(CORE_DIR / "words.png")

    # How much each translated word looks like the English name (only meaningful within Latin script).
    look = {lang: np.array([spelling_similarity(t, w) for t, w in zip(labels[lang], words)]) for lang in LANGS}
    spelling = pd.DataFrame({"word": words, **{f"{lang}": labels[lang] for lang in LANGS if lang != "en"},
                             **{f"similarity_{lang}": look[lang].round(3) for lang in LANGS if lang != "en"}})
    spelling.to_csv(CORE_DIR / "spelling.csv", index=False)

    rows, split_rows = [], []
    ranks = {"word": words, "category": [c["category"] for c in concepts]}
    site = {"words": words, "labels": labels, "category": ranks["category"],
            "langs": {lang: {"name": LANG_NAMES[lang], "script": SCRIPTS[lang]} for lang in LANGS},
            "spelling": {lang: look[lang].round(3).tolist() for lang in LANGS},
            "photos_per_concept": manifest["photos_per_concept"], "sample_seed": manifest["sample_seed"],
            "pairs": ["_".join(p) for p in PAIRS], "models": {}}
    for key in args.models:
        t_model = time.time()
        cache = EMBEDDINGS_DIR / f"core_{key}.npz"
        if args.from_cache:
            with np.load(cache) as z:
                if list(z["words"]) != words:
                    raise ValueError(f"{cache} holds other concepts; rerun without --from-cache")
                E = {k: z[k] for k in ("photo", *LANGS)}
        else:
            enc = load_encoder(key)
            E = {"photo": np.stack([enc(p).mean(axis=0) for p in photos])}   # (n, D) mean photo embedding
            E.update({lang: enc(word_images[lang]) for lang in LANGS})        # (n, D) one embedding per word image
            del enc
            np.savez(cache, words=words, **E)
        sims = {}
        for q, c in PAIRS:
            pair = f"{q}_{c}"
            for variant in ("centered", "raw"):
                S = similarity(E[q], E[c], centered=variant == "centered")
                ci_low, ci_high = bootstrap_ci(correct_ranks(S) == 1, N_BOOT, SEED)
                rows.append({
                    "model": key, "pair": pair, "lang": q, "against": c, "variant": variant, "n": n,
                    "top1": topk_accuracy(S, 1), "ci_low": ci_low, "ci_high": ci_high, "top5": topk_accuracy(S, 5),
                    "chance_top1": 1 / n, "chance_top5": 5 / n,
                    "median_rank": float(np.median(correct_ranks(S))),
                    "match_cos": float(np.diag(S).mean()), "gap": match_gap(S),
                    "p_perm": permutation_pvalue(S, N_PERM, SEED),
                })
            sims[pair] = similarity(E[q], E[c])
            r = correct_ranks(sims[pair])
            ranks[f"{key}_{pair}"] = r
            if SCRIPTS[q] == "Latin" and q != "en":  # same alphabet: split by whether the word looks like English
                like = look[q] >= COGNATE
                for name, mask in (("looks like English", like), ("does not", ~like)):
                    split_rows.append({"model": key, "pair": pair, "group": name, "n": int(mask.sum()),
                                       "top1": float((r[mask] == 1).mean()) if mask.any() else float("nan")})
        site["models"][key] = {pair: np.round(S.astype(float), 3).tolist() for pair, S in sims.items()}
        plot_heatmaps(key, sims, CORE_DIR / f"heatmap_{key}.png")
        print(f"{key}: {time.time() - t_model:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    split = pd.DataFrame(split_rows)
    df.to_csv(CORE_DIR / "metrics.csv", index=False, float_format="%.4f")
    split.to_csv(CORE_DIR / "spelling_split.csv", index=False, float_format="%.4f")
    pd.DataFrame(ranks).to_csv(CORE_DIR / "ranks.csv", index=False)
    site["metrics"] = json.loads(df[df.variant == "centered"].round(4).to_json(orient="records"))
    site["spelling_split"] = json.loads(split.round(4).to_json(orient="records"))
    site["cognate_threshold"] = COGNATE
    (CORE_DIR / "site_data.json").write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")))

    c = df[df.variant == "centered"]
    for against in ("photo", "en"):
        print(f"\nrank-1 share, word image against {'photos' if against == 'photo' else 'English word image'} (chance {1 / n:.2f})")
        print(c[c.against == against].pivot(index="model", columns="lang", values="top1")
              .reindex(index=args.models, columns=[l for l in LANGS if (l, against) in PAIRS])
              .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nSpanish and French, split by spelling similarity to the English name")
    print(split.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{n} concepts, {n_photos} photos, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
