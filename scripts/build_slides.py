"""HTML slide deck for the 8-minute talk: one file, images embedded, every number read from our results.

    python -m scripts.build_slides [--out site/slides.html]
    python -m scripts.build_slides --deck elec4542 --out site/slides_elec4542.html

--deck picks which title slide to keep: a <section> with data-deck="<other deck>" is dropped.

Sources (all committed): results/ahmetsukrukilic/core/ (metrics.csv, ranks.csv, site_data.json,
spelling_split.csv, rendering.csv, words.png, scrambled.csv, textrate/textrate_metrics.csv, textrate/textrate_gate.csv, nearest/*.png, generated/dinov3_h/*/lemon.jpg),
results/k3ngi-b/core/crosslang_embeddings.csv, data/paper_table2.csv, and site/slides_assets/
(the ViT diagram from Wikipedia, CC BY 4.0; the recipe tiles from scripts/slide_word_vector.py --tiles).

Several slides show ImageNet photos (lemon photos, the recipe backgrounds): keep the file local and
check the team's photo rule (.ledgers/plans/presentation-slides.md) before sharing a PDF of it.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "results" / "ahmetsukrukilic" / "core"
CROSS = ROOT / "results" / "k3ngi-b" / "core"
TEXTRATE = ROOT / "results" / "ahmetsukrukilic" / "textrate"
ASSETS = ROOT / "site" / "slides_assets"
TEMPLATE = ROOT / "site" / "slides_template.html"
WORD = "lemon"
RUSSIAN_EXAMPLES = ("fly", "sock", "crib", "bathtub", "washer")  # FINDINGS section 2: native Russian words
SHEET_TILE, WORD_TILE, PER_ROW = 88, 224, 10
FRAME = 4  # scripts/nearest_photos.py framed(): 4 px on every edge
MODELS = ("dinov3_h", "clip_b16", "untrained_vitb")


def data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    else:
        img.save(buf, format=fmt, optimize=True)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def word_tile(words_png: Image.Image, langs: list[str], n_words: int, lang: str, i: int) -> Image.Image:
    rows = -(-n_words // PER_ROW)
    r, c = langs.index(lang) * rows + i // PER_ROW, i % PER_ROW
    return words_png.crop((c * WORD_TILE, r * WORD_TILE, (c + 1) * WORD_TILE, (r + 1) * WORD_TILE))


def sheet_tiles(model: str, lang: str, i: int, k: int = 9) -> list[Image.Image]:
    sheet = Image.open(CORE / "nearest" / f"{model}_{lang}.png")
    y = i * SHEET_TILE
    f = FRAME  # nearest_photos.py draws a 4 px green/grey frame into each tile: crop it off
    return [sheet.crop((j * SHEET_TILE + f, y + f, (j + 1) * SHEET_TILE - f, y + SHEET_TILE - f)) for j in range(1, k + 1)]


def images(site: dict) -> dict[str, str]:
    words, langs = site["words"], list(site["labels"])
    i = words.index(WORD)
    wp = Image.open(CORE / "words.png")
    out = {f"word_{l}": data_url(word_tile(wp, langs, len(words), l, i), "PNG") for l in langs}
    for w in RUSSIAN_EXAMPLES:
        j = words.index(w)
        out[f"ru_{w}"] = data_url(word_tile(wp, langs, len(words), "ru", j), "PNG")
    for lang in ("en", "zh"):
        for k, t in enumerate(sheet_tiles("dinov3_h", lang, i)):
            out[f"near_{lang}_{k + 1}"] = data_url(t)
    for cond in ("photo", "en", "es", "ru", "zh"):
        out[f"gen_{cond}"] = data_url(Image.open(CORE / "generated" / "dinov3_h" / cond / f"{WORD}.jpg"))
    for p in sorted((ASSETS / "recipe").glob("*.png")):
        out[f"recipe_{p.stem}"] = data_url(Image.open(p), "PNG")
    out["vit"] = data_url(Image.open(ASSETS / "vit_wikipedia.png"), "PNG")
    out["meme"] = data_url(Image.open(ASSETS / "meme.png"))
    out["monkey"] = data_url(Image.open(ASSETS / "monkey.png"), "PNG")  # green screen removed, transparent background
    out["mosque_clip"] = data_url(without_rows(MOSQUE, [(MOSQUE_AR_TOP, MOSQUE_AR_BOTTOM)]), "PNG")
    cross = Image.open(CROSS / "crosslang" / "heatmap_embedding_dinov3_h_pixels_final.png")
    out["crosslang_dino"] = data_url(cross.crop((0, CROSS_TITLE_BOTTOM, cross.width, cross.height)), "PNG")  # figure title cut off
    return out



# clip_b16_concept_mosque.png (Ahmet's nearest-photo examples): one row per language.
# The Arabic row is cut out between the middles of the white gaps around it (rows 711-735 and 876-901).
MOSQUE = ASSETS / "clip_b16_concept_mosque.png"  # copy of Ahmet's results/ahmetsukrukilic/core/nearest/examples/ figure
MOSQUE_AR_TOP, MOSQUE_AR_BOTTOM = 723, 888
CROSS_TITLE_BOTTOM = 39  # crosslang heatmap: the suptitle ink spans rows 12-32, the panel titles start at 46


def without_rows(path: Path, cuts: list[tuple[int, int]]) -> Image.Image:
    """The image with the horizontal bands [top, bottom) removed."""
    img = Image.open(path).convert("RGB")
    keep, y = [], 0
    for top, bottom in sorted(cuts):
        keep.append(img.crop((0, y, img.width, top))); y = bottom
    keep.append(img.crop((0, y, img.width, img.height)))
    out = Image.new("RGB", (img.width, sum(k.height for k in keep)), "white")
    off = 0
    for k in keep:
        out.paste(k, (0, off)); off += k.height
    return out


def numbers(site: dict) -> dict:
    words = site["words"]
    i = words.index(WORD)
    m = pd.read_csv(CORE / "metrics.csv")
    m = m[(m.against == "photo") & (m.variant == "centered")]
    top1 = {f"{r.model}_{r.lang}": r.top1 for r in m.itertuples()}
    en = m[m.lang == "en"].set_index("model")
    ranks = pd.read_csv(CORE / "ranks.csv").set_index("word")

    def averages(lang: str) -> list[dict]:
        row = site["models"]["dinov3_h"][f"{lang}_photo"][i]
        order = sorted(range(len(row)), key=lambda j: -row[j])
        return [{"name": words[j], "cos": row[j], "right": j == i} for j in order[:5]]

    split = pd.read_csv(CORE / "spelling_split.csv")
    look = split[(split.model == "untrained_vitb") & (split.group == "looks like English")].set_index("pair").top1
    cross = pd.read_csv(CROSS / "crosslang_embeddings.csv")
    cross = cross[(cross.output == "embedding") & (cross.stage == "final") & (cross.lang_a == "en") & (cross.lang_b == "ru")]
    rend = pd.read_csv(CORE / "rendering.csv")
    hand = rend[(rend.model == "dinov3_h") & (rend.lang == "en") & (rend.font == "hand") & (rend.size_rule == "lang")].top1
    paper = pd.read_csv(ROOT / "data" / "paper_table2.csv").dropna(subset=["ours"]).set_index("ours")
    return {
        "top1": top1, "n": int(en.loc["dinov3_h", "n"]), "chance": float(en.loc["dinov3_h", "chance_top1"]),
        "langs": site["langs"], "labels_lemon": {l: site["labels"][l][i] for l in site["labels"]},
        "lemon_en": averages("en"), "lemon_zh": averages("zh"),
        "lemon_rank": {l: int(ranks.loc[WORD, f"dinov3_h_{l}_photo"]) for l in site["labels"]},
        "ours": {k: {"top1": float(en.loc[k, "top1"]), "median": float(en.loc[k, "median_rank"]),
                     "cos": float(en.loc[k, "match_cos"])} for k in MODELS},
        "paper": {k: {"top10": float(paper.loc[k, "w2c_top10"]), "median": float(paper.loc[k, "w2c_median_rank"]),
                      "cos": float(paper.loc[k, "matched_cos"])} for k in MODELS},
        "ru_examples": {w: {"label": site["labels"]["ru"][words.index(w)],
                            "rank": int(ranks.loc[w, "dinov3_h_ru_photo"])} for w in RUSSIAN_EXAMPLES},
        "ru_hits": {k: round(top1[f"{k}_ru"] * len(words)) for k in MODELS},
        "fr_lookalike_untrained": {"to_word": float(look["fr_en"]), "to_photo": float(look["fr_photo"])},
        "en_ru_cross": {r.model: float(r.top1) for r in cross.itertuples()},
        "hand_en_dino": float(hand.iloc[0]),
        "paper_protocol": json.loads((ROOT / "results" / "uffe0520" / "core" / "paper_protocol.json").read_text()),
        "textrate": textrate(),
    }


def textrate() -> dict:
    """Text-rate slide: rank-1 per rate (all fonts, all words, mean of 3 seeds) and the ADR-TR11 gate."""
    m = pd.read_csv(TEXTRATE / "textrate_metrics.csv")
    m = m[(m.level == "rate") & (m.fonts == "all") & (m.words == "all")]
    rows = {}
    for r in m.itertuples():
        key = "untrained" if r.train == "untrained" else f"r{int(r.rate)}"
        rows.setdefault(key, {})[r.lang] = {"rank1": r.rank1, "ci_low": r.ci_low, "ci_high": r.ci_high}
    g = pd.read_csv(TEXTRATE / "textrate_gate.csv").set_index("condition")
    pooled = g.loc["b_pooled_r50_minus_r00"]
    scr = pd.read_csv(CORE / "scrambled.csv").set_index(["model", "lang"]).top1
    return {"rows": rows, "gate_pass": bool(g.loc["gate", "pass"]), "dino_scr": float(scr["dinov3_h", "en_scr"]),
            "diff": float(pooled.value), "diff_low": float(pooled.ci_low), "diff_high": float(pooled.ci_high),
            "seeds_pass": int(g.loc[[c for c in g.index if c.startswith("a_seed")], "pass"].sum())}


DECKS = ("nlp", "elec4542")


def select_deck(html: str, deck: str) -> str:
    """Drop every <section> tagged for another deck (data-deck="..."); untagged slides stay in all decks."""
    for other in DECKS:
        if other != deck:
            html = re.sub(rf'\n*<section [^>]*data-deck="{other}"[^>]*>.*?</section>', "", html, flags=re.S)
    if 'data-deck="' + deck + '"' not in html:
        raise ValueError(f"no slide tagged data-deck=\"{deck}\" in {TEMPLATE.name}")
    return html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "slides.html")
    ap.add_argument("--deck", choices=DECKS, default="nlp",
                    help="nlp: team talk (default); elec4542: individual ELEC4542 video")
    args = ap.parse_args()
    site = json.loads((CORE / "site_data.json").read_text())
    payload = {"img": images(site), "num": numbers(site)}
    html = select_deck(TEMPLATE.read_text(), args.deck)
    if html.count("/*DATA*/") != 1:
        raise ValueError(f"{TEMPLATE.name} must contain /*DATA*/ once")
    args.out.write_text(html.replace("/*DATA*/", json.dumps(payload, ensure_ascii=False)))
    print(f"{args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
