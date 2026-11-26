"""Build the interactive results page: site/template.html + the latest results -> site/index.html.

    python -m scripts.build_site

Run after scripts.run_core (and, optionally, scripts.seed_check and scripts.generate --words ...). The output is one self-contained file;
open it in a browser.
"""

from __future__ import annotations

import base64
import io
import json

import pandas as pd
from PIL import Image

from src.config import CORE_DIR, ROOT


GENERATED_MODEL = "dinov3_h"
THUMB = 264  # shown at 132 px, so sharp on high-density screens


def generated() -> dict | None:
    """Pictures from scripts/generate.py (the --words pilot), as inline thumbnails with classifier ranks."""
    csv = CORE_DIR / f"generated_{GENERATED_MODEL}_subset.csv"
    folder = CORE_DIR / "generated" / GENERATED_MODEL
    if not csv.exists() or not folder.exists():
        return None
    df = pd.read_csv(csv)
    conditions, words = list(dict.fromkeys(df.condition)), list(dict.fromkeys(df.word))
    img: dict[str, dict[str, str]] = {}
    for c in conditions:
        img[c] = {}
        for w in words:
            buf = io.BytesIO()
            Image.open(folder / c / f"{w}.jpg").convert("RGB").resize((THUMB, THUMB), Image.LANCZOS).save(buf, "JPEG", quality=78)
            img[c][w] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    rank = {c: {r.word: int(r.rank_1000) for r in df[df.condition == c].itertuples()} for c in conditions}
    return {"model": GENERATED_MODEL, "conditions": conditions, "words": words, "rank": rank, "img": img}


def vlm() -> dict | None:
    """Per-layer curves from scripts/run_vlm.py: rank-1 share per pair and language, and median lens ranks."""
    files = [CORE_DIR / n for n in ("vlm_layers.csv", "vlm_logit_lens.csv", "vlm_meta.json")]
    if not all(f.exists() for f in files):
        return None
    df, lens, meta = pd.read_csv(files[0]), pd.read_csv(files[1], keep_default_na=False), json.loads(files[2].read_text())
    layers = {r: {p: {l: [None if pd.isna(v) else v for v in g.sort_values("layer").top1.round(4)] for l, g in d.groupby("lang")}
                  for p, d in dr.groupby("pair")} for r, dr in df.groupby("readout")}
    ci = {r: {p: {l: {k: [None if pd.isna(v) else v for v in g.sort_values("layer")[f"ci_{k}"].round(4)] for k in ("low", "high")}
                      for l, g in d.groupby("lang")} for p, d in dr.groupby("pair")} for r, dr in df.groupby("readout")} \
        if "ci_low" in df else None
    med = lens.groupby(["route", "lang", "layer"])[["rank_en", "rank_zh"]].median().reset_index()
    panels = {}
    for (route, lang), g in med.groupby(["route", "lang"]):
        g = g.sort_values("layer")
        panels[route + ("_" + lang if lang else "")] = {"en": g.rank_en.tolist(), "zh": g.rank_zh.tolist()}
    return {"meta": meta, "layers": layers, "ci": ci, "lens": panels}


def crosslang() -> dict | None:
    """SPEC X flow from scripts/run_crosslang_compare.py: the figure and the per-step table.

    Read from this user's results if they hold crosslang_flow.csv, else from the first other results/<user>/
    that does (the crosslang runs were made under one user, results/k3ngi-b/); the folder is shown on the page.
    """
    core = next((d for d in [CORE_DIR, *sorted((ROOT / "results").glob("*/core"))]
                 if (d / "crosslang_flow.csv").exists() and (d / "crosslang_flow.png").exists()), None)
    if core is None:
        return None
    df = pd.read_csv(core / "crosslang_flow.csv")
    cols = ["path", "step", "order", "group", "top1", "ci_low_mean", "ci_high_mean", "same", "chance_same"]
    rows = json.loads(df[cols].to_json(orient="records", double_precision=15))
    fig = "data:image/png;base64," + base64.b64encode((core / "crosslang_flow.png").read_bytes()).decode()
    return {"source": str(core.relative_to(ROOT)), "rows": rows, "figure": fig, "qwen": qwen_pictures(core)}


SHEET_ROWS = 8  # concepts shown from each contact sheet (rows of 50); the full sheets are in results/
SHEET_WIDTH = 900


def sheet_crop(path, rows: int = SHEET_ROWS) -> str:
    """Top `rows` concept rows of a 50-row contact sheet (generate.contact_sheet) as an inline JPEG."""
    im = Image.open(path).convert("RGB")
    head = 26  # header row with the column names
    row_h = (im.height - head) / 50
    im = im.crop((0, 0, im.width, round(head + rows * row_h)))
    im = im.resize((SHEET_WIDTH, round(im.height * SHEET_WIDTH / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def qwen_pictures(core) -> dict | None:
    """C12 (pictures drawn from Qwen's layer-36 vector) beside C08 (drawn from DINOv3-H): per stage and pair
    group the mean rank-1 share and the mean of the rows' intervals; label agreement against chance; labels
    right per condition; crops of both contact sheets. None when C12's files are missing."""
    from src.crosslang import CLEAN_PAIRS

    names = ["crosslang_qwen_pictures.csv", "crosslang_qwen_label_agreement.csv", "crosslang_qwen_picture_labels.csv",
             "crosslang_pictures.csv", "crosslang_label_agreement.csv", "crosslang_picture_labels.csv",
             "crosslang_qwen_pictures.jpg", "crosslang_pictures_dinov3_h.jpg"]
    if not all((core / n).exists() for n in names):
        return None
    latin = {("en", "es"), ("en", "fr"), ("es", "fr")}
    clean = {tuple(sorted(p)) for p in CLEAN_PAIRS}
    groups = {"clean": lambda a, b: tuple(sorted((a, b))) in clean,
              "latin": lambda a, b: tuple(sorted((a, b))) in latin, "all": lambda a, b: True}

    def means(df):
        out = {}
        for g, keep in groups.items():
            d = df[[keep(a, b) for a, b in zip(df.lang_a, df.lang_b)]]
            out[g] = {"top1": d.top1.mean(), "lo": d.ci_low.mean(), "hi": d.ci_high.mean()}
        return out

    def agree(df):
        out = {}
        for g, keep in groups.items():
            d = df[[keep(a, b) for a, b in zip(df.lang_a, df.lang_b)]]
            out[g] = {"same": d.same.mean(), "chance": d.chance_same.mean()}
        return out

    paths = {}
    for key, csv, stages in (("qwen", "crosslang_qwen_pictures.csv", ("LM", "bridge", "picture")),
                             ("dino", "crosslang_pictures.csv", ("dino", "bridge", "picture"))):
        df = pd.read_csv(core / csv)
        df = df[df.lang_b != "photo"]
        paths[key] = [{"stage": s, **{"groups": means(df[df.stage == s])}} for s in stages]
    labels = {k: pd.read_csv(core / f).groupby("cond").correct.mean().round(4).to_dict()
              for k, f in (("qwen", "crosslang_qwen_picture_labels.csv"), ("dino", "crosslang_picture_labels.csv"))}
    return {"paths": paths,
            "agree": {"qwen": agree(pd.read_csv(core / "crosslang_qwen_label_agreement.csv")),
                      "dino": agree(pd.read_csv(core / "crosslang_label_agreement.csv"))},
            "labels": labels,
            "sheets": {"qwen": sheet_crop(core / "crosslang_qwen_pictures.jpg"),
                       "dino": sheet_crop(core / "crosslang_pictures_dinov3_h.jpg")},
            "rows": SHEET_ROWS}


def main() -> None:
    data = json.loads((CORE_DIR / "site_data.json").read_text())
    seeds = CORE_DIR / "seed_check.csv"
    data["seeds"] = json.loads(pd.read_csv(seeds)[["model", "seed", "top1"]].to_json(orient="records")) if seeds.exists() else []
    data["generated"] = generated()
    data["vlm"] = vlm()
    data["crosslang"] = crosslang()
    template = (ROOT / "site" / "template.html").read_text()
    if template.count("/*DATA*/") != 1:
        raise ValueError("site/template.html must contain the /*DATA*/ marker exactly once")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "site" / "index.html"
    out.write_text(template.replace("/*DATA*/", payload))
    print(f"{out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
