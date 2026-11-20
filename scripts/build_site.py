"""Build the interactive results page: site/template.html + the latest results -> site/index.html.

    python -m scripts.build_site

Run after scripts.run_core (and scripts.seed_check, optional). The output is one self-contained file;
open it in a browser.
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import CORE_DIR, ROOT


def main() -> None:
    data = json.loads((CORE_DIR / "site_data.json").read_text())
    seeds = CORE_DIR / "seed_check.csv"
    data["seeds"] = json.loads(pd.read_csv(seeds)[["model", "seed", "top1"]].to_json(orient="records")) if seeds.exists() else []
    template = (ROOT / "site" / "template.html").read_text()
    if template.count("/*DATA*/") != 1:
        raise ValueError("site/template.html must contain the /*DATA*/ marker exactly once")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "site" / "index.html"
    out.write_text(template.replace("/*DATA*/", payload))
    print(f"{out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
