"""SPEC V+3, behaviour against representation: does the VLM name what its last layer retrieves?

    python -m scripts.run_behaviour --smoke   # 3 concepts; prints replies, writes nothing
    python -m scripts.run_behaviour           # 50 concepts, 4 languages x (pixels, text) + photo

Needs the saved hidden states of run_vlm (Part V) and run_conflict (V+1, for the one photo per concept).
Writes results/<user>/core/: vlm_behaviour.csv, vlm_behaviour_summary.csv, vlm_behaviour.png.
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
from src.behaviour import is_correct, names_of, summarize
from src.compare import correct_ranks, similarity
from src.concepts import load_class_names, load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES, PHOTO_MANIFEST
from src.outputs import adapter_meta, check_adapter_args, tagged
from src.render import render_words
from src.vlm import VLM, VLM_ID, VLM_KEY, blank_images

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
# Questions (SPEC V+3; the word-image ones changed after smoke tests, see SPEC). "english" is the one in
# the 2x2; "read" only says whether the model can read the word at all.
ASK = {
    ("photo", "english"): "What is shown in this image? Answer with one word.",
    ("pixels", "english"): "What is the English word for what is written in this image? Answer with one word.",
    ("pixels", "read"): "What word is written in this image? Answer with the word only.",
    ("text", "english"): "What is the English word for this? Answer with one word.",
}
LAYER = -1  # last layer, last-token read-out


def hits(Q: np.ndarray, C: np.ndarray) -> np.ndarray:
    return correct_ranks(similarity(Q[:, LAYER], C[:, LAYER])) == 1


def plot(summary: pd.DataFrame, out_path) -> None:
    summary = summary[summary.ask == "english"].reset_index(drop=True)
    labels = [("photo" if r.route == "photo" else f"{LANG_NAMES[r.lang]} {'word image' if r.route == 'pixels' else 'typed'}")
              for r in summary.itertuples()]
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(max(11, 0.75 * len(summary)), 4.2))
    ax.bar(x - 0.2, summary.correct, 0.4, label="gives an English name of the concept", color="#d62728")
    ax.bar(x + 0.2, summary.hit_rank1, 0.4, label="rank-1 retrieval hit, last layer", color="#1f77b4")
    for i, r in enumerate(summary.itertuples()):
        ax.text(i, max(r.correct, r.hit_rank1) + 0.03, f"agree {r.agreement:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("share of 50 concepts")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title(f"{VLM_ID}: what it says against what its last layer retrieves", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 concepts; prints replies, writes nothing")
    ap.add_argument("--adapter", help="Q07 LoRA adapter folder; merged into the model; reads the run_vlm and run_conflict states of the same --tag")
    ap.add_argument("--tag", help="suffix for every output name (needed with --adapter), e.g. lm_seed0")
    args = ap.parse_args()
    try:
        check_adapter_args(args.adapter, args.tag, loads_model=True)
    except ValueError as e:
        ap.error(str(e))
    t0 = time.time()
    out = lambda name: CORE_DIR / tagged(name, args.tag)  # noqa: E731

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    with np.load(EMBEDDINGS_DIR / tagged(f"vlm_{VLM_KEY}.npz", args.tag)) as z:
        if list(z["words"]) != words:
            raise ValueError("Part V hidden states hold other concepts; rerun python -m scripts.run_vlm")
        H = {k: z[f"last__{k}"] for k in ["photo", *[f"{r}_{l}" for l in LANGS for r in ("pixels", "text")]]}
    with np.load(EMBEDDINGS_DIR / tagged(f"vlm_conflict_{VLM_KEY}.npz", args.tag)) as z:
        if list(z["words"]) != words:
            raise ValueError("V+1 hidden states hold other concepts; rerun python -m scripts.run_conflict")
        pick, H["one_photo"] = z["pick"], z["last__none"]
    photos = load_photos(manifest)
    one_photo = np.stack([p[k] for p, k in zip(photos, pick)])

    labels = {lang: [load_translations(lang)[w] for w in words] for lang in LANGS}
    all_langs = {lang: load_translations(lang) for lang in LANG_NAMES}
    synonyms = {r["word"]: r["class_name"] for r in load_class_names()}
    names = [names_of(synonyms[w], [all_langs[l][w] for l in LANG_NAMES]) for w in words]
    names_en = [names_of(synonyms[w], []) for w in words]

    n = len(words)
    inputs = []  # (lang, route, ask, images, slots, hit)
    for lang in LANGS:
        word_images, hit = render_words(labels[lang], lang), hits(H[f"pixels_{lang}"], H["photo"])
        for ask in ("english", "read"):
            inputs.append((lang, "pixels", ask, word_images, [ASK["pixels", ask]] * n, hit))
        inputs.append((lang, "text", "english", blank_images(n), [f"{w}\n{ASK['text', 'english']}" for w in labels[lang]],
                       hits(H[f"text_{lang}"], H["photo"])))
    inputs.append(("", "photo", "english", one_photo, [ASK["photo", "english"]] * n, hits(H["one_photo"], H["text_en"])))

    idx = range(3) if args.smoke else range(len(words))
    vlm = VLM(adapter=args.adapter)
    print(f"loaded {VLM_ID}{' + ' + args.adapter if args.adapter else ''} on {vlm.device}: {time.time() - t0:.0f} s",
          flush=True)
    rows = []
    for lang, route, ask, images, slots, hit in inputs:
        for i in idx:
            reply = vlm.reply(images[i], slots[i], max_new_tokens=12).strip()
            rows.append({"lang": lang, "route": route, "ask": ask, "word": words[i], "reply": reply,
                         "correct": is_correct(reply, names[i]), "correct_en": is_correct(reply, names_en[i]),
                         "hit_rank1": bool(hit[i])})
        print(f"{route} {ask} {lang}: {time.time() - t0:.0f} s", flush=True)
    del vlm
    df = pd.DataFrame(rows)
    if args.smoke:
        print(df.to_string(index=False))
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return

    summary = pd.DataFrame([{"lang": lang, "route": route, "ask": ask,
                             **summarize(g["correct_en" if ask == "english" else "correct"].to_numpy(),
                                         g.hit_rank1.to_numpy())}
                            for (lang, route, ask), g in df.groupby(["lang", "route", "ask"], sort=False)])
    df.to_csv(out("vlm_behaviour.csv"), index=False)
    summary.to_csv(out("vlm_behaviour_summary.csv"), index=False, float_format="%.4f")
    plot(summary, out("vlm_behaviour.png"))
    if args.adapter:  # the base run writes no meta file; a tagged run records which adapter made it
        out("vlm_behaviour_meta.json").write_text(json.dumps(
            {"model": VLM_ID, "adapter": adapter_meta(args.adapter)}, indent=1))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{len(df)} replies, {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
