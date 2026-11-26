"""SPEC X family 2, the text generator (ADR-XL05): for one concept in two languages, is what Qwen2.5-VL-3B is
about to say the same?

    python -m scripts.run_crosslang_text --smoke   # 3 concepts x 7 languages; prints replies and checks, writes nothing
    python -m scripts.run_crosslang_text           # 50 concepts x 7 languages: one states pass, 350 replies

Each word image gets the question ASK["pixels", "english"] of scripts/run_behaviour.py. Three outputs, route
pixels, read-out last: the hidden state at the question's last token (layers 0-36), the next-token
distribution from the last layer (softmax and log-softmax of VLM.lens, float64, full vocabulary), and the
greedy reply (at most 12 new tokens). Scored with src/crosslang.py. Needs data/fonts and Pillow with raqm.
Writes results/<user>/core/: crosslang_text.csv, crosslang_text_lookalike.csv, crosslang_replies.csv,
crosslang_reply_agreement.csv, crosslang/heatmap_text_qwen25_vl_3b_pixels_{prob,logprob,state_L36}.png.
Arrays go to results/<user>/embeddings/crosslang_text_qwen25_vl_3b.npz (not committed).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from scripts.run_behaviour import ASK
from scripts.run_qwen_states import require_raqm
from src.behaviour import is_correct, names_of
from src.concepts import load_class_names, load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST
from src.crosslang import (AGREEMENT_COLUMNS, CLEAN_PAIRS, COLUMNS, LANGS, LOOKALIKE_PAIRS, agreement_rows,
                           lookalike_rows, normalize_reply, pair_rows, plot_heatmap)
from src.render import render_words
from src.vlm import VLM, VLM_ID, VLM_KEY

SLOT = ASK["pixels", "english"]
CHUNK = 50  # rows per VLM.lens call
META = {"output": "text", "model": VLM_KEY, "route": "pixels", "readout": "last"}
LOOKALIKE_COLUMNS = (*COLUMNS[:6], "lang_a", "lang_b", "group", "n", "top1_ab", "top1_ba", "cos_same")
REPLY_COLUMNS = ("lang", "word", "shown", "reply", "norm_reply", "correct_en", "argmax_token", "first_token_ok")
GROUPS = {"all": None, "clean": [set(p) for p in CLEAN_PAIRS], "Latin": [set(p) for p in LOOKALIKE_PAIRS[:3]]}


def build_inputs(n: int | None = None) -> tuple[list[str], dict[str, list[str]], dict[str, np.ndarray]]:
    """Manifest concepts (the first n, or all), the word shown in each language, and its word images."""
    words = [c["word"] for c in json.loads(PHOTO_MANIFEST.read_text())["concepts"]][:n]
    shown = {lang: [load_translations(lang)[w] for w in words] for lang in LANGS}
    return words, shown, {lang: render_words(shown[lang], lang) for lang in LANGS}


def run_model(vlm, images: dict[str, np.ndarray], slot: str) -> dict[str, dict]:
    """The only part that needs Qwen. One VLM.states call for every image (all slots equal, so no padding),
    next-token logits = VLM.lens on the last layer, one greedy reply per image.
    Returns {"last", "logits", "reply", "argmax_token"}, each language -> its rows in concept order."""
    t0 = time.time()
    every = np.concatenate([images[lang] for lang in LANGS])
    last = vlm.states(every, [slot] * len(every))["last"]
    logits = np.concatenate([vlm.lens(last[i:i + CHUNK, -1]) for i in range(0, len(last), CHUNK)])
    print(f"states and logits for {len(every)} images: {time.time() - t0:.0f} s", flush=True)
    tok = vlm.processor.tokenizer
    argmax_token = [tok.decode([int(i)]) for i in logits.argmax(axis=1)]
    replies = []
    for lang in LANGS:
        replies += [vlm.reply(im, slot, max_new_tokens=12).strip() for im in images[lang]]
        print(f"replies {lang}: {time.time() - t0:.0f} s", flush=True)
    n = len(images[LANGS[0]])

    def split(X):
        return {lang: X[k * n:(k + 1) * n] for k, lang in enumerate(LANGS)}

    return {"last": split(last), "logits": split(logits), "reply": split(replies), "argmax_token": split(argmax_token)}


def replies_table(words: list[str], shown: dict[str, list[str]], out: dict[str, dict]) -> pd.DataFrame:
    """One row per language and concept. correct_en: English names only, as V+3. first_token_ok: the reply
    starts with the decoded lens argmax (stripped)."""
    synonyms = {r["word"]: r["class_name"] for r in load_class_names()}
    rows = []
    for lang in LANGS:
        for i, w in enumerate(words):
            reply, top = out["reply"][lang][i], out["argmax_token"][lang][i]
            rows.append({"lang": lang, "word": w, "shown": shown[lang][i], "reply": reply,
                         "norm_reply": normalize_reply(reply),
                         "correct_en": is_correct(reply, names_of(synonyms[w], [])),
                         "argmax_token": top, "first_token_ok": reply.startswith(top.strip())})
    return pd.DataFrame(rows, columns=REPLY_COLUMNS)


def behaviour_check(replies: pd.DataFrame, path) -> pd.DataFrame | None:
    """Replies next to vlm_behaviour.csv (route pixels, ask english) for the languages that file has."""
    if not path.exists():
        return None
    b = pd.read_csv(path, keep_default_na=False)
    b = b[(b.route == "pixels") & (b.ask == "english")][["lang", "word", "reply"]]
    return replies.merge(b, on=["lang", "word"], suffixes=("", "_b"))


def print_checks(replies: pd.DataFrame, merged: pd.DataFrame | None) -> None:
    ok = replies.first_token_ok
    print(f"first-token check: {int(ok.sum())} of {len(ok)} ({ok.mean():.1%}) replies start with the lens argmax")
    for r in replies[~ok].itertuples():
        print(f"  first token differs: {r.lang} {r.word}: reply {r.reply!r}, argmax {r.argmax_token!r}")
    if merged is None:
        print("vlm_behaviour.csv not found in CORE_DIR; reply check skipped")
    else:
        same = merged.reply == merged.reply_b
        print(f"replies equal to vlm_behaviour.csv: {int(same.sum())} of {len(merged)} ({same.mean():.1%}), "
              f"languages {sorted(merged.lang.unique())}")
        for r in merged[~same].itertuples():
            print(f"  differs: {r.lang} {r.word}: now {r.reply!r}, vlm_behaviour {r.reply_b!r}")
    empty = replies[replies.norm_reply == ""]
    print(f"empty normalized replies (never agree, ADR-XL13): {len(empty)}")
    for r in empty.itertuples():
        print(f"  empty: {r.lang} {r.word}: reply {r.reply!r}")


def text_rows(last: dict[str, np.ndarray], E: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """crosslang_text.csv: stage state (one row set per layer), then prob and logprob (layer empty)."""
    rows = [{**META, "stage": "state", **r} for r in pair_rows(last)]
    for stage in ("prob", "logprob"):
        rows += [{**META, "stage": stage, **r} for r in pair_rows(E[stage])]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["layer"] = df["layer"].astype("Int64")
    return df


def lookalike_table(last: dict[str, np.ndarray], prob: dict[str, np.ndarray], shown: dict[str, list[str]],
                    layer: int) -> pd.DataFrame:
    """crosslang_text_lookalike.csv: stage prob (layer empty) and stage state at the given layer."""
    rows = [{**META, "stage": "prob", "layer": None, **r} for r in lookalike_rows(prob, shown)]
    at_layer = {lang: X[:, layer] for lang, X in last.items()}
    rows += [{**META, "stage": "state", "layer": layer, **r} for r in lookalike_rows(at_layer, shown)]
    df = pd.DataFrame(rows, columns=LOOKALIKE_COLUMNS)
    df["layer"] = df["layer"].astype("Int64")
    return df


def group_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean top1 per stage (state at its last layer) and pair group, for the printout."""
    top = df.layer.max()
    d = df[(df.stage != "state") | (df.layer == top)]
    pair = [{a, b} for a, b in zip(d.lang_a, d.lang_b)]
    out = {}
    for name, members in GROUPS.items():
        keep = np.ones(len(d), bool) if members is None else np.array([p in members for p in pair])
        out[name] = d[keep].groupby("stage", sort=False).top1.mean()
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="3 concepts x 7 languages; prints replies and checks, writes nothing")
    args = ap.parse_args()
    require_raqm()
    t0 = time.time()

    words, shown, images = build_inputs(3 if args.smoke else None)
    vlm = VLM()
    print(f"loaded {VLM_ID} on {vlm.device}: {time.time() - t0:.0f} s; slot {SLOT!r}", flush=True)
    out = run_model(vlm, images, SLOT)
    del vlm
    replies = replies_table(words, shown, out)
    merged = behaviour_check(replies, CORE_DIR / "vlm_behaviour.csv")

    if args.smoke:
        print(replies.to_string(index=False))
        print_checks(replies, merged)
        print(f"smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return

    from scipy.special import log_softmax, softmax

    logits64 = {lang: out["logits"][lang].astype(np.float64) for lang in LANGS}
    E = {"prob": {lang: softmax(X, axis=1) for lang, X in logits64.items()},
         "logprob": {lang: log_softmax(X, axis=1) for lang, X in logits64.items()}}
    layer = out["last"][LANGS[0]].shape[1] - 1  # 36: the last block's output
    df = text_rows(out["last"], E)
    look = lookalike_table(out["last"], E["prob"], shown, layer)
    agree = pd.DataFrame(agreement_rows({lang: g.norm_reply.tolist() for lang, g in replies.groupby("lang")},
                                        {lang: g.correct_en.to_numpy() for lang, g in replies.groupby("lang")}),
                         columns=AGREEMENT_COLUMNS)

    CORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EMBEDDINGS_DIR / f"crosslang_text_{VLM_KEY}.npz", words=words,
             **{f"last__{lang}": out["last"][lang].astype(np.float32) for lang in LANGS},
             **{f"logits__{lang}": out["logits"][lang].astype(np.float16) for lang in LANGS})
    df.to_csv(CORE_DIR / "crosslang_text.csv", index=False)
    look.to_csv(CORE_DIR / "crosslang_text_lookalike.csv", index=False)
    replies.to_csv(CORE_DIR / "crosslang_replies.csv", index=False)
    agree.to_csv(CORE_DIR / "crosslang_reply_agreement.csv", index=False)
    titles = {"prob": "next-token probabilities", "logprob": "next-token log-probabilities",
              f"state_L{layer}": f"hidden state at the question's last token, layer {layer}"}
    for name, title in titles.items():
        d = df[(df.stage == "state") & (df.layer == layer)] if name.startswith("state") else df[df.stage == name]
        plot_heatmap(d, f"{VLM_ID}, word image of A vs B: {title}",
                     CORE_DIR / "crosslang" / f"heatmap_text_{VLM_KEY}_pixels_{name}.png")

    print_checks(replies, merged)
    own = (replies.norm_reply == replies.shown.map(normalize_reply)).groupby(replies.lang, sort=False).mean()
    print("share of replies that are the shown word itself:", own.round(2).to_dict())
    print(f"\nmean top1 by stage and pair group (state at layer {layer}; chance {1 / len(words):.2f})")
    print(group_means(df).to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nreply agreement")
    print(agree.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{len(df)} rows, {len(replies)} replies, {len(agree)} pairs, {time.time() - t0:.0f} s total. "
          f"Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
