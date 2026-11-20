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


def main() -> None:
    data = json.loads((CORE_DIR / "site_data.json").read_text())
    seeds = CORE_DIR / "seed_check.csv"
    data["seeds"] = json.loads(pd.read_csv(seeds)[["model", "seed", "top1"]].to_json(orient="records")) if seeds.exists() else []
    data["generated"] = generated()
    template = (ROOT / "site" / "template.html").read_text()
    if template.count("/*DATA*/") != 1:
        raise ValueError("site/template.html must contain the /*DATA*/ marker exactly once")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "site" / "index.html"
    out.write_text(template.replace("/*DATA*/", payload))
    print(f"{out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
