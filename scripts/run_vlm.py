"""Part V: inside one vision-language model, where does the image of a word meet the word and the thing?

    python -m scripts.run_vlm --smoke        # 3 concepts, 2 photos each: does the model load and expose every layer?
    python -m scripts.run_vlm                # 50 concepts, 4 languages, 3 routes, every layer
    python -m scripts.run_vlm --from-cache   # recompute tables and figures from the saved hidden states
    python -m scripts.run_vlm --layers-only  # only vlm_layers.csv and vlm_layers.png, from the saved states, no model

Routes, template and read-outs are defined in src/vlm.py. Needs data/photos and data/fonts, as run_core.
Writes results/<user>/core/: vlm_layers.csv, vlm_logit_lens.csv, vlm_layers.png, vlm_logit_lens.png,
vlm_meta.json. Hidden states go to results/<user>/embeddings/vlm_<model>.npz (not committed).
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

from scripts.run_core import load_photos
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, PHOTO_MANIFEST
from src.outputs import adapter_meta, check_adapter_args, tagged
from src.render import render_words
from src.vlm import FILLER, N_PERM_LAYER, READOUTS, VLM, VLM_ID, VLM_KEY, blank_images, layer_rows, token_ranks

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
# (query route, query language, candidate route, candidate language); "photo" has no language.
PAIRS = ([("pixels", lang, "text", lang) for lang in LANGS]
         + [("pixels", lang, "photo", "") for lang in LANGS]
         + [("text", lang, "photo", "") for lang in LANGS]
         + [("pixels", "zh", "text", "en"), ("pixels", "en", "text", "zh")])
COLORS = {"en": "#1f77b4", "es": "#ff7f0e", "fr": "#9467bd", "ru": "#2ca02c", "ar": "#8c564b",
          "ja": "#e377c2", "zh": "#d62728"}


def key_of(route: str, lang: str) -> str:
    return "photo" if route == "photo" else f"{route}_{lang}"


def pair_name(q_route: str, q_lang: str, c_route: str, c_lang: str) -> str:
    if c_lang and c_lang != q_lang:
        return f"{q_route}_{q_lang}_{c_route}_{c_lang}"
    return f"{q_route}_{c_route}"


def extract(vlm: VLM, labels: dict[str, list[str]], word_images: dict[str, np.ndarray],
            photos: list[np.ndarray]) -> dict[str, np.ndarray]:
    """{"<readout>__<route>_<lang>" or "<readout>__photo": (n, layers, D)}."""
    n = len(photos)
    H = {}
    for lang in LANGS:
        for route, images, slots in (("pixels", word_images[lang], [FILLER] * n),
                                     ("text", blank_images(n), labels[lang])):
            states = vlm.states(images, slots)
            for r in READOUTS:
                H[f"{r}__{route}_{lang}"] = states[r]
    per_photo = vlm.states(np.concatenate(photos), [FILLER] * sum(len(p) for p in photos))
    bounds = np.cumsum([0] + [len(p) for p in photos])
    for r in READOUTS:  # mean over each concept's photos, as in Part I
        H[f"{r}__photo"] = np.stack([per_photo[r][a:b].mean(axis=0) for a, b in zip(bounds[:-1], bounds[1:])])
    return H


def lens_table(vlm: VLM, H: dict[str, np.ndarray], words: list[str], labels: dict[str, list[str]]) -> pd.DataFrame:
    """Rank of the English and of the Mandarin word's first sub-token, at the last-token read-out."""
    ids = {lang: [vlm.first_token_ids(w) for w in labels[lang]] for lang in ("en", "zh")}
    rows = []
    for name in [key_of(route, lang) for lang in LANGS for route in ("pixels", "text")] + ["photo"]:
        route, _, lang = name.partition("_")
        X = H[f"last__{name}"]
        for layer in range(X.shape[1]):
            logits = vlm.lens(X[:, layer])
            r_en, r_zh = token_ranks(logits, ids["en"]), token_ranks(logits, ids["zh"])
            rows += [{"layer": layer, "word": w, "lang": lang, "route": route, "rank_en": int(a), "rank_zh": int(b)}
                     for w, a, b in zip(words, r_en, r_zh)]
    return pd.DataFrame(rows)


def layers_table(H: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for readout in READOUTS:
        for q_route, q_lang, c_route, c_lang in PAIRS:
            Q, C = H[f"{readout}__{key_of(q_route, q_lang)}"], H[f"{readout}__{key_of(c_route, c_lang)}"]
            for row in layer_rows(Q, C):
                rows.append({"model": VLM_KEY, "readout": readout, "pair": pair_name(q_route, q_lang, c_route, c_lang),
                             "lang": q_lang, **row})
    return pd.DataFrame(rows)


def plot_layers(df: pd.DataFrame, out_path) -> None:
    """Rows: read-out. Columns: the three route pairs. One line per language, rank-1 share by layer."""
    pairs = (("pixels_text", "word image → typed word"), ("pixels_photo", "word image → photos"),
             ("text_photo", "typed word → photos"))
    fig, axes = plt.subplots(len(READOUTS), 3, figsize=(15, 4.2 * len(READOUTS)), sharex=True, sharey=True, squeeze=False)
    chance = 1 / df.n.iloc[0]
    for i, readout in enumerate(READOUTS):
        for j, (pair, title) in enumerate(pairs):
            ax = axes[i, j]
            for lang in LANGS:
                d = df[(df.readout == readout) & (df.pair == pair) & (df.lang == lang)].sort_values("layer")
                ax.plot(d.layer, d.top1, color=COLORS[lang], label=LANG_NAMES[lang], lw=1.8)
                ax.fill_between(d.layer, d.ci_low, d.ci_high, color=COLORS[lang], alpha=0.12, lw=0)
            ax.axhline(chance, color="gray", ls=":", lw=1)
            ax.set_title(f"{title} ({readout} read-out)", fontsize=11)
            ax.set_ylim(-0.02, 1.02)
            if i == len(READOUTS) - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if j == 0:
                ax.set_ylabel("rank-1 share")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{VLM_ID}: same concept, different route, by layer (bands: 95% bootstrap interval; dotted: chance)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_lens(lens: pd.DataFrame, out_path) -> None:
    """Mandarin question: for each way of showing the model a concept, which word rises first?"""
    panels = (("pixels", "zh", "image of the Mandarin word"), ("text", "zh", "Mandarin word typed"),
              ("pixels", "en", "image of the English word"), ("photo", "", "photo of the thing"))
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    for ax, (route, lang, title) in zip(axes, panels):
        d = lens[(lens.route == route) & (lens.lang == lang)].groupby("layer")[["rank_en", "rank_zh"]].median()
        ax.plot(d.index, d.rank_en, color=COLORS["en"], label="English word", lw=1.8)
        ax.plot(d.index, d.rank_zh, color=COLORS["zh"], label="Mandarin word", lw=1.8)
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("median rank of the word's first token (1 = top)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"{VLM_ID}: logit lens at the last template token", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 concepts, 2 photos each; prints checks, writes nothing")
    ap.add_argument("--from-cache", action="store_true", help="reuse saved hidden states (the logit lens still loads the model)")
    ap.add_argument("--layers-only", action="store_true",
                    help="rebuild vlm_layers.csv and vlm_layers.png from saved hidden states; no model, lens untouched")
    ap.add_argument("--adapter", help="Q07 LoRA adapter folder; merged into the model before any hidden state is read")
    ap.add_argument("--tag", help="suffix for every output name (needed with --adapter), e.g. lm_seed0")
    args = ap.parse_args()
    try:
        check_adapter_args(args.adapter, args.tag, loads_model=not args.layers_only)
    except ValueError as e:
        ap.error(str(e))
    t0 = time.time()
    out = lambda name: CORE_DIR / tagged(name, args.tag)  # noqa: E731
    cache = EMBEDDINGS_DIR / tagged(f"vlm_{VLM_KEY}.npz", args.tag)
    if args.layers_only:
        with np.load(cache) as z:
            H = {k: z[k] for k in z.files if k != "words"}
        df = layers_table(H)
        df.to_csv(out("vlm_layers.csv"), index=False, float_format="%.4f")
        plot_layers(df, out("vlm_layers.png"))
        print(f"{out('vlm_layers.csv').name} and {out('vlm_layers.png').name} rebuilt from {cache} in {time.time() - t0:.0f} s")
        return

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts = manifest["concepts"]
    photos = load_photos(manifest)
    if args.smoke:
        concepts, photos = concepts[:3], [p[:2] for p in photos[:3]]
    words = [c["word"] for c in concepts]
    labels = {}
    for lang in LANGS:
        tr = load_translations(lang)
        labels[lang] = [tr[w] for w in words]
    word_images = {lang: render_words(labels[lang], lang) for lang in LANGS}

    vlm = VLM(adapter=args.adapter)
    print(f"loaded {VLM_ID}{' + ' + args.adapter if args.adapter else ''} on {vlm.device}: {time.time() - t0:.0f} s",
          flush=True)
    n_image_tokens = vlm.image_token_count()
    replies = {"pixels_en": vlm.reply(word_images["en"][0], FILLER), "pixels_zh": vlm.reply(word_images["zh"][0], FILLER),
               "text_en": vlm.reply(blank_images(1)[0], labels["en"][0]), "photo": vlm.reply(photos[0][0], FILLER)}
    template = vlm.prompt("{slot}")
    print(f"template: {template!r}")
    print(f"image tokens per image: {n_image_tokens}; layers (with embeddings): {vlm.n_layers}")
    for k, v in replies.items():
        print(f"reply for {k} ({words[0]}): {v!r}")

    t1 = time.time()
    if args.from_cache:
        with np.load(cache) as z:
            if list(z["words"]) != words:
                raise ValueError(f"{cache} holds other concepts; rerun without --from-cache")
            H = {k: z[k] for k in z.files if k != "words"}
    else:
        H = extract(vlm, labels, word_images, photos)
    n_forward = len(LANGS) * 2 * len(words) + sum(len(p) for p in photos)
    print(f"hidden states: {time.time() - t1:.0f} s for {n_forward} inputs", flush=True)
    shape = H["last__photo"].shape
    if shape[:2] != (len(words), vlm.n_layers) or not all(np.isfinite(v).all() for v in H.values()):
        raise RuntimeError(f"bad hidden states: shape {shape}, finite {all(np.isfinite(v).all() for v in H.values())}")

    if args.smoke:
        lens = lens_table(vlm, H, words, labels)
        last = lens[(lens.layer == vlm.n_layers - 1) & (lens.route == "text")]
        print(f"states per route: {shape} (concepts, layers, width), all finite")
        print("logit lens, last layer, typed word (rank of its own first token):")
        print(last[["word", "lang", "rank_en", "rank_zh"]].to_string(index=False))
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    if not args.from_cache:
        np.savez(cache, words=words, **H)
    lens = lens_table(vlm, H, words, labels)
    vocab = vlm.model.lm_head.out_features
    del vlm
    df = layers_table(H)
    df.to_csv(out("vlm_layers.csv"), index=False, float_format="%.4f")
    lens.to_csv(out("vlm_logit_lens.csv"), index=False)
    plot_layers(df, out("vlm_layers.png"))
    plot_lens(lens, out("vlm_logit_lens.png"))
    meta = {"model": VLM_ID, "key": VLM_KEY, "template": template, "filler": FILLER,
            "image_tokens": n_image_tokens, "vocab": vocab, "layers": int(shape[1]), "width": int(shape[2]), "n": len(words),
            "langs": list(LANGS), "readouts": list(READOUTS), "n_perm": N_PERM_LAYER, "replies": replies,
            "photos_per_concept": manifest["photos_per_concept"]}
    if args.adapter:
        meta["adapter"] = adapter_meta(args.adapter)
    out("vlm_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    for readout in READOUTS:
        d = df[df.readout == readout]
        best = d.loc[d.groupby(["pair", "lang"]).top1.idxmax(), ["pair", "lang", "layer", "top1", "median_rank", "p"]]
        print(f"\nbest layer per pair, {readout} read-out (chance {1 / len(words):.2f})")
        print(best.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{len(words)} concepts, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
