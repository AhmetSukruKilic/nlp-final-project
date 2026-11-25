"""Draw a picture from each example word's embedding: what does the model think this word looks like?

    python -m scripts.nn_decode [--model dinov3_h] [--scope examples|wrong] [--langs ...] [--steps 20]

Builds on scripts/nn_examples.py (the words) and scripts/generate.py (the decoder). Nothing new is
trained except the same ridge bridge generate.py fits on photos of the 950 untested ImageNet classes.

1. Words: every (language, word) of --model in results/<user>/core/nn_examples.csv (--scope examples,
   the per-language right and wrong picks plus the cross-language concept rows), or every word the model
   gets wrong at rank 1 in --langs (--scope wrong; more pictures, a stronger test).
2. Each word-image embedding minus its language's mean goes through the bridge into the decoder, one seed
   (SEED). The mean photo embedding of every tested concept is decoded the same way: the ceiling.
3. An independent ImageNet classifier (ConvNeXt-Tiny, generate.CLASSIFIER) labels each picture, restricted
   to the tested concepts. For a word the model gets wrong, the label is "true" (its own concept), "pick"
   (the model's rank-1 pick) or "neither". Shares per language get a 95% bootstrap interval over words,
   next to two chance levels: 1/50, and the classifier's own label frequencies over all word decodes.

Writes (committed): results/<user>/core/nn_decode_<model>[_wrong].csv (one row per picture),
nn_decode_<model>[_wrong]_summary.csv, nn_decode_<model>[_wrong].jpg (decoded pictures only, no photos).
Writes (gitignored): single pictures in results/<user>/core/generated/<model>/nn_decode/ (reused on the
next run unless --redraw) and figures with ImageNet photos in results/<user>/core/nearest/decode/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.generate import bridge_data, classify, draw, fit_bridge, load_decoder, to_decoder_space
from scripts.nn_decode_figures import contact_sheet, language_figures
from src.compare import bootstrap_ci
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, MODELS, N_BOOT, PHOTO_MANIFEST, SEED
from src.decode_eval import (OUTCOMES, chance_levels, decode_jobs, label_diversity, outcome_summary, outcomes,
                             restricted_labels)
from src.neighbours import rank1_predictions


def load_core(model: str, words: list[str]) -> dict[str, np.ndarray]:
    path = EMBEDDINGS_DIR / f"core_{model}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m scripts.run_core --models {model}")
    core = dict(np.load(path))
    if list(core["words"]) != words:
        raise ValueError("core embeddings do not match the photo manifest; rerun scripts.run_core")
    return core


def wrong_jobs(core: dict, words: list[str], langs: list[str]) -> pd.DataFrame:
    """Every word the model gets wrong at rank 1 (word image against mean photo), for --scope wrong."""
    rows = []
    for lang in langs:
        trans = load_translations(lang)
        pred = rank1_predictions(core[lang], core["photo"])
        rows += [{"lang": lang, "word": w, "shown": trans[w], "rank1_concept": words[pred[i]], "views": "all"}
                 for i, w in enumerate(words) if pred[i] != i]
    return pd.DataFrame(rows).assign(right=False)


def check_picks(jobs: pd.DataFrame, core: dict, words: list[str]) -> int:
    """Rank-1 picks recomputed from the core embeddings must equal those in nn_examples.csv."""
    bad = 0
    for lang, g in jobs.groupby("lang"):
        pred = rank1_predictions(core[lang], core["photo"])
        bad += sum(words[pred[words.index(w)]] != p for w, p in zip(g["word"], g["rank1_concept"]))
    return bad


def picture_path(root: Path, cond: str, word: str) -> Path:
    return root / cond / f"{word}.png"


def draw_missing(todo: list[tuple[str, str, np.ndarray]], root: Path, args, bridge: dict, device: str) -> None:
    """Draw (condition, word, direction) triples whose picture is not on disk yet; PNG keeps reruns exact."""
    if not args.redraw:
        todo = [t for t in todo if not picture_path(root, t[0], t[1]).exists()]
    if not todo:
        return
    print(f"drawing {len(todo)} pictures", flush=True)
    pipe = load_decoder(device)
    t0 = time.time()
    for n, (cond, word, v) in enumerate(todo, start=1):
        im = draw(pipe, to_decoder_space(v[None], bridge), args.steps, args.size, SEED)[0]
        path = picture_path(root, cond, word)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} drawn, {(time.time() - t0) / n:.1f} s each", flush=True)
    del pipe


def label_pictures(paths: list[Path], tested: np.ndarray, device: str) -> pd.DataFrame:
    from timm.data import ImageNetInfo

    info = ImageNetInfo()
    logits = classify([Image.open(p).convert("RGB") for p in paths], device)
    top1 = logits.argmax(axis=1)
    return pd.DataFrame({"label50": restricted_labels(logits, tested),
                         "imagenet_top1": [info.index_to_description(int(i)).split(",")[0] for i in top1]})


def per_picture_table(jobs: pd.DataFrame, words: list[str], labels: pd.DataFrame, model: str) -> pd.DataFrame:
    """Word rows then one "photo" row per concept, with the classifier's label and the outcome."""
    photo = pd.DataFrame({"lang": "photo", "word": words, "shown": words, "rank1_concept": words,
                          "views": "ceiling", "right": True})
    df = pd.concat([jobs, photo], ignore_index=True)
    idx = {w: i for i, w in enumerate(words)}
    true = df["word"].map(idx).to_numpy()
    pick = df["rank1_concept"].map(idx).to_numpy()
    label = labels["label50"].to_numpy()
    df = df.assign(decoded_as=[words[i] for i in label], outcome=outcomes(label, true, pick),
                   imagenet_top1=labels["imagenet_top1"].to_numpy())
    df.insert(0, "model", model)
    return df


def summarise(df: pd.DataFrame, words: list[str]) -> pd.DataFrame:
    """Wrong and all words per language and pooled, right words pooled, the photo ceiling; chance levels."""
    idx = {w: i for i, w in enumerate(words)}
    word_rows = df[df["lang"] != "photo"]
    pool = word_rows["decoded_as"].map(idx).to_numpy()
    parts = []
    # "all": every decoded word, so "true" is plain top-1 accuracy among the tested concepts per language,
    # to set against the photo ceiling below.
    for group, sel in (("wrong", ~word_rows["right"]), ("right", word_rows["right"]),
                       ("all", pd.Series(True, index=word_rows.index))):
        g = word_rows[sel.astype(bool)]
        if g.empty:
            continue
        by_lang = outcome_summary(g, N_BOOT, SEED) if group != "right" else pd.DataFrame()
        pooled = outcome_summary(g.assign(lang="all"), N_BOOT, SEED)
        for _, row in pd.concat([by_lang, pooled], ignore_index=True).iterrows():
            s = g if row["lang"] == "all" else g[g["lang"] == row["lang"]]
            ch = chance_levels(pool, s["word"].map(idx).to_numpy(), s["rank1_concept"].map(idx).to_numpy(),
                               len(words))
            parts.append({"group": group, **row.to_dict(), **ch,
                          "label_diversity": label_diversity(s["decoded_as"].map(idx).to_numpy())})
    photo = df[df["lang"] == "photo"]
    hit = (photo["outcome"] == "true").to_numpy(dtype=float)
    low, high = bootstrap_ci(hit, N_BOOT, SEED)
    parts.append({"group": "ceiling", "lang": "photo", "n": len(photo), "true": hit.mean(), "true_ci_low": low,
                  "true_ci_high": high, "chance_uniform": 1 / len(words),
                  "label_diversity": label_diversity(photo["decoded_as"].map(idx).to_numpy())})
    return pd.DataFrame(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov3_h", choices=list(MODELS))
    ap.add_argument("--scope", default="examples", choices=["examples", "wrong"])
    ap.add_argument("--langs", nargs="+", default=list(LANG_NAMES), choices=list(LANG_NAMES),
                    help="languages for --scope wrong")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--k", type=int, default=6, help="nearest photos per row in the figures")
    ap.add_argument("--redraw", action="store_true", help="draw every picture again instead of reusing")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    from src.embed import pick_device

    t0, device = time.time(), pick_device()
    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    tested = np.array([c["imagenet_index"] for c in manifest["concepts"]])
    core = load_core(args.model, words)
    if args.scope == "examples":
        jobs = decode_jobs(pd.read_csv(CORE_DIR / "nn_examples.csv"), args.model)
        print(f"{len(jobs)} words from nn_examples.csv; picks that differ from core embeddings: "
              f"{check_picks(jobs, core, words)}", flush=True)
    else:
        jobs = wrong_jobs(core, words, args.langs)
        print(f"{len(jobs)} wrong words in {' '.join(args.langs)}", flush=True)

    bridge = fit_bridge(**bridge_data(args.model, set(tested.tolist()), device, force=False))
    print(f"bridge: lambda {bridge['lambda']}, held-out cosine {bridge['heldout_cosine']:.3f}", flush=True)
    centered = {lang: core[lang] - core[lang].mean(axis=0) for lang in jobs["lang"].unique()}
    todo = [(lang, w, centered[lang][words.index(w)]) for lang, w in zip(jobs["lang"], jobs["word"])]
    todo += [("photo", w, core["photo"][i] - bridge["mx"]) for i, w in enumerate(words)]
    root = CORE_DIR / "generated" / args.model / "nn_decode"
    draw_missing(todo, root, args, bridge, device)

    paths = [picture_path(root, cond, w) for cond, w, _ in todo]
    df = per_picture_table(jobs, words, label_pictures(paths, tested, device), args.model)
    df["picture"] = [str(p.relative_to(CORE_DIR)) for p in paths]
    summary = summarise(df, words)
    summary.insert(0, "model", args.model)
    summary["bridge_heldout_cosine"] = bridge["heldout_cosine"]
    stem = f"nn_decode_{args.model}" + ("_wrong" if args.scope == "wrong" else "")
    df.to_csv(CORE_DIR / f"{stem}.csv", index=False)
    summary.to_csv(CORE_DIR / f"{stem}_summary.csv", index=False, float_format="%.4f")
    contact_sheet(df, words).save(CORE_DIR / f"{stem}.jpg", quality=85)
    if args.no_figures or args.scope == "wrong":
        print("no figures with photos for this run (--no-figures or --scope wrong)", flush=True)
    else:
        out = CORE_DIR / "nearest" / "decode"
        language_figures(df, words, args.model, args.k, out)
        print(f"figures with photos in {out}", flush=True)
    cols = ["group", "lang", "n"] + [c for o in OUTCOMES for c in (o, f"{o}_ci_low", f"{o}_ci_high")] + \
        ["chance_uniform", "chance_true_empirical", "chance_pick_empirical", "label_diversity"]
    print(summary[[c for c in cols if c in summary]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"{time.time() - t0:.0f} s total. Tables and contact sheet in {CORE_DIR}")


if __name__ == "__main__":
    main()
