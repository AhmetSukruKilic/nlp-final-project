"""Paired test DINOv3-H vs CLIP-B/16 within the spelling groups of Spanish and French (report Table 2).

    python -m scripts.run_spelling_paired

The words of each language are split by spelling similarity to the English name (look-alike at or above
0.5, the threshold of scripts/run_core.py). Within each group: rank-1 shares of the two models, their
difference with a 95% paired bootstrap interval, and the exact McNemar p. Holm's adjustment is applied over
the 4 tests of the table. Reads results/ahmetsukrukilic/core/ranks.csv and spelling.csv (no model runs) and
writes <CORE_DIR>/spelling_paired.csv.
"""

from __future__ import annotations

import pandas as pd

from src.compare import holm, paired_difference
from src.config import CORE_DIR, N_BOOT, ROOT, SEED

SOURCE = ROOT / "results" / "ahmetsukrukilic" / "core"
LOOK_ALIKE = 0.5
LANGS = ("es", "fr")


def main() -> None:
    for name in ("ranks.csv", "spelling.csv"):
        if not (SOURCE / name).exists():
            raise FileNotFoundError(f"missing {SOURCE / name}")
    ranks = pd.read_csv(SOURCE / "ranks.csv")
    spelling = pd.read_csv(SOURCE / "spelling.csv")
    merged = ranks.merge(spelling, on="word", validate="one_to_one")
    if len(merged) != len(ranks):
        raise ValueError("ranks.csv and spelling.csv do not cover the same words")

    rows = []
    for lang in LANGS:
        look_alike = merged[f"similarity_{lang}"] >= LOOK_ALIKE
        for group, mask in (("look-alike", look_alike), ("different spelling", ~look_alike)):
            part = merged[mask]
            a = part[f"dinov3_h_{lang}_photo"].to_numpy() == 1
            b = part[f"clip_b16_{lang}_photo"].to_numpy() == 1
            rows.append({"lang": lang, "group": group, "n": len(part), "dinov3_h": a.mean(), "clip_b16": b.mean(),
                         **paired_difference(a, b, N_BOOT, SEED)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].to_numpy())
    out = CORE_DIR / "spelling_paired.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
