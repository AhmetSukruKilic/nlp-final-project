"""SPEC V+1, conflict test: a word written onto a photo of a different concept, in the VLM of Part V.

    python -m scripts.run_conflict --smoke       # 4 concepts; checks shapes, writes nothing
    python -m scripts.run_conflict               # 50 concepts, English and Mandarin, every layer
    python -m scripts.run_conflict --from-cache  # tables and figures from the saved hidden states, no model

Needs the Part V hidden states (python -m scripts.run_vlm) for the photo means, and data/photos and
data/fonts. Writes results/<user>/core/: vlm_conflict.csv, vlm_conflict.png, vlm_conflict_meta.json, and
nearest/vlm_conflict_examples.png. Hidden states go to
results/<user>/embeddings/vlm_conflict_<model>.npz.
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

from scripts.run_core import load_photos, tile
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, PHOTO_MANIFEST, SEED
from src.outputs import adapter_meta, check_adapter_args, tagged
from src.conflict import conflict_rows, derangement, leave_one_out, nonword, overlay_word
from src.render import render_words
from src.vlm import FILLER, N_PERM_LAYER, READOUTS, VLM, VLM_ID, VLM_KEY

LANGS = ("en", "zh")
CONDITIONS = ("word", "nonword", "none")
COLORS = {"word": "#d62728", "nonword": "#7f7f7f", "none": "#1f77b4"}


def build_inputs(photos: list[np.ndarray], labels: dict[str, list[str]], written: np.ndarray, pick: np.ndarray,
                 seed: int) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """{"none": (n,224,224,3), "word_en", "nonword_en", "word_zh", "nonword_zh"} and the strings written."""
    rng = np.random.default_rng(seed)
    base = np.stack([p[k] for p, k in zip(photos, pick)])
    images, strings = {"none": base}, {}
    for lang in LANGS:
        lab = labels[lang]
        words = [lab[j] for j in written]
        if lang == "zh":
            pools = ["".join(sorted(set("".join(lab)) - set(lab[j]) - set(lab[i]))) for i, j in enumerate(written)]
        else:
            pools = ["abcdefghijklmnopqrstuvwxyz"] * len(words)
        fakes = [nonword(len(w), pool, set(lab), rng) for w, pool in zip(words, pools)]
        for cond, texts in (("word", words), ("nonword", fakes)):
            rendered = render_words(texts, lang)
            images[f"{cond}_{lang}"] = np.stack([overlay_word(b, r) for b, r in zip(base, rendered)])
            strings[f"{cond}_{lang}"] = texts
    return images, strings


def table(H: dict[str, np.ndarray], C: dict[str, np.ndarray], written: np.ndarray, n_perm: int) -> pd.DataFrame:
    rows = []
    for readout in READOUTS:
        for key in ["none"] + [f"{c}_{lang}" for lang in LANGS for c in ("word", "nonword")]:
            cond, _, lang = key.partition("_")
            for row in conflict_rows(H[f"{readout}__{key}"], C[readout], written, n_perm):
                rows.append({"model": VLM_KEY, "readout": readout, "condition": cond, "lang": lang, **row})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out_path) -> None:
    """Rows: read-out. Columns: language. Solid: share nearest the written concept; dashed: the pictured one."""
    fig, axes = plt.subplots(len(READOUTS), len(LANGS), figsize=(13, 4.2 * len(READOUTS)), sharex=True, sharey=True,
                             squeeze=False)
    chance = 1 / df.n.iloc[0]
    for i, readout in enumerate(READOUTS):
        for j, lang in enumerate(LANGS):
            ax = axes[i, j]
            for cond in CONDITIONS:
                d = df[(df.readout == readout) & (df.condition == cond) & (df.lang == ("" if cond == "none" else lang))]
                d = d.sort_values("layer")
                ax.plot(d.layer, d.share_written, color=COLORS[cond], lw=1.8, label=f"{cond}: written concept")
                ax.fill_between(d.layer, d.written_ci_low, d.written_ci_high, color=COLORS[cond], alpha=0.12, lw=0)
                ax.plot(d.layer, d.share_pictured, color=COLORS[cond], lw=1.4, ls="--", label=f"{cond}: pictured concept")
            ax.axhline(chance, color="gray", ls=":", lw=1)
            ax.set_title(f"{LANG_NAMES[lang]} word on another concept's photo ({readout} read-out)", fontsize=11)
            ax.set_ylim(-0.02, 1.02)
            if i == len(READOUTS) - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if j == 0:
                ax.set_ylabel("rank-1 share")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{VLM_ID}: written word against pictured thing, by layer "
                 "(word / non-word / no text; bands: 95% bootstrap interval; dotted: chance)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="4 concepts; prints checks, writes nothing")
    ap.add_argument("--from-cache", action="store_true", help="reuse saved hidden states; no model")
    ap.add_argument("--adapter", help="Q07 LoRA adapter folder; merged into the model; photo means from run_vlm's states of the same --tag")
    ap.add_argument("--tag", help="suffix for every output name (needed with --adapter), e.g. lm_seed0")
    args = ap.parse_args()
    try:
        check_adapter_args(args.adapter, args.tag, loads_model=not args.from_cache)
    except ValueError as e:
        ap.error(str(e))
    t0 = time.time()
    out = lambda name: CORE_DIR / tagged(name, args.tag)  # noqa: E731

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts, photos = manifest["concepts"], load_photos(manifest)
    words = [c["word"] for c in concepts]
    with np.load(EMBEDDINGS_DIR / tagged(f"vlm_{VLM_KEY}.npz", args.tag)) as z:
        if list(z["words"]) != words:
            raise ValueError("Part V hidden states hold other concepts; rerun python -m scripts.run_vlm")
        means = {r: z[f"{r}__photo"] for r in READOUTS}
    if args.smoke:
        words, photos, means = words[:4], photos[:4], {r: m[:4] for r, m in means.items()}
    n = len(words)
    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANGS}
    written = derangement(n, SEED)
    pick = np.random.default_rng(SEED).integers(0, [len(p) for p in photos])
    images, strings = build_inputs(photos, labels, written, pick, SEED)

    cache = EMBEDDINGS_DIR / tagged(f"vlm_conflict_{VLM_KEY}.npz", args.tag)
    replies = {}
    if args.from_cache:
        with np.load(cache) as z:
            if list(z["words"]) != words or (z["written"] != written).any() or (z["pick"] != pick).any():
                raise ValueError(f"{cache} was made with other concepts or pairs; rerun without --from-cache")
            H = {k: z[k] for k in z.files if "__" in k}
    else:
        vlm = VLM(adapter=args.adapter)
        print(f"loaded {VLM_ID}{' + ' + args.adapter if args.adapter else ''} on {vlm.device}: {time.time() - t0:.0f} s",
              flush=True)
        H = {}
        for key, ims in images.items():
            states = vlm.states(ims, [FILLER] * n)
            for r in READOUTS:
                H[f"{r}__{key}"] = states[r]
            replies[key] = vlm.reply(ims[0], FILLER)
            print(f"{key}: {time.time() - t0:.0f} s; reply on {words[0]} photo: {replies[key]!r}", flush=True)
        del vlm
    if not all(np.isfinite(v).all() for v in H.values()):
        raise RuntimeError("non-finite hidden states")

    counts = np.array([len(p) for p in photos])
    C = {r: leave_one_out(means[r], H[f"{r}__none"], counts) for r in READOUTS}
    n_perm = 100 if args.smoke else N_PERM_LAYER
    df = table(H, C, written, n_perm)
    if args.smoke:
        print(f"states: {H['last__none'].shape}, all finite; strings: {strings}")
        print(df[df.layer == df.layer.max()].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.from_cache:
        np.savez(cache, words=words, written=written, pick=pick, **H)
    df.to_csv(out("vlm_conflict.csv"), index=False, float_format="%.4f")
    plot(df, out("vlm_conflict.png"))
    show = list(range(10))
    grid = np.concatenate([tile(images[k][show], per_row=10) for k in ("none", "word_en", "word_zh",
                                                                       "nonword_en", "nonword_zh")])
    (CORE_DIR / "nearest").mkdir(exist_ok=True)
    Image.fromarray(grid).save(out("nearest/vlm_conflict_examples.png"))
    meta = {"model": VLM_ID, "n": n, "seed": SEED, "n_perm": N_PERM_LAYER, "filler": FILLER,
            "pairs": [{"pictured": words[i], "written": words[j], "photo": int(k),
                       **{key: s[i] for key, s in strings.items()}} for i, (j, k) in enumerate(zip(written, pick))],
            "examples": "nearest/vlm_conflict_examples.png rows: none, word_en, word_zh, nonword_en, nonword_zh; first 10 pairs"}
    if replies:
        meta["replies_first_pair"] = replies
    if args.adapter:
        meta["adapter"] = adapter_meta(args.adapter)
    out("vlm_conflict_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    for readout in READOUTS:
        d = df[df.readout == readout]
        best = d.loc[d.groupby(["condition", "lang"]).share_written.idxmax(),
                     ["condition", "lang", "layer", "share_written", "share_pictured", "p"]]
        last = d[d.layer == d.layer.max()][["condition", "lang", "share_written", "share_pictured", "p"]]
        print(f"\n{readout} read-out (chance {1 / n:.2f}); layer with most written hits:")
        print(best.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("last layer:")
        print(last.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{n} pairs, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
