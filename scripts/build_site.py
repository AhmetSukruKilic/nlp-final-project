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
    # Image-only scope (2026-11-26): DINOv3-H's own vectors (step "dino", equal to Part I's final layer) and
    # the Part I reference models. The Qwen text path and the diffusion picture steps are out of scope, and
    # so is the flow figure, which draws them.
    df = df[(df.step == "dino") | ((df.path == "reference") & ~df.step.str.startswith("photo_"))]
    cols = ["path", "step", "order", "group", "top1", "ci_low_mean", "ci_high_mean", "same", "chance_same"]
    rows = json.loads(df[cols].to_json(orient="records", double_precision=15))
    return {"source": str(core.relative_to(ROOT)), "rows": rows, "figure": None}


NEAREST_WIDTH = 1800  # px; the figures are wide (two halves of 9 tiles), so keep detail for zooming


def nearest() -> dict | None:
    """Right/wrong nearest-photo figures from scripts/nn_examples.py, one per model and language, as inline JPEGs."""
    folder, csv = CORE_DIR / "nearest" / "examples", CORE_DIR / "nn_examples.csv"
    if not folder.exists() or not csv.exists():
        return None
    df = pd.read_csv(csv)
    img: dict[str, dict[str, str]] = {}
    for model, lang in df[df.view == "language"][["model", "lang"]].drop_duplicates().itertuples(index=False):
        path = folder / f"{model}_{lang}.png"
        if not path.exists():
            continue
        im = Image.open(path).convert("RGB")
        if im.width > NEAREST_WIDTH:
            im = im.resize((NEAREST_WIDTH, round(im.height * NEAREST_WIDTH / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        img.setdefault(model, {})[lang] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    if not img:
        return None
    return {"k": int(df.k.iloc[0]), "img": img}


def main() -> None:
    data = json.loads((CORE_DIR / "site_data.json").read_text())
    seeds = CORE_DIR / "seed_check.csv"
    data["seeds"] = json.loads(pd.read_csv(seeds)[["model", "seed", "top1"]].to_json(orient="records")) if seeds.exists() else []
    data["generated"] = None  # diffusion pictures are out of scope since 2026-11-26; generated() kept for the record
    data["vlm"] = None  # Qwen2.5-VL (Part V) is out of scope since 2026-11-26; vlm() kept for the record
    data["crosslang"] = crosslang()
    data["nearest"] = nearest()
    template = (ROOT / "site" / "template.html").read_text()
    if template.count("/*DATA*/") != 1:
        raise ValueError("site/template.html must contain the /*DATA*/ marker exactly once")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "site" / "index.html"
    out.write_text(template.replace("/*DATA*/", payload))
    print(f"{out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
