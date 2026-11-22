"""Paired test of the difference between DINOv3-H and CLIP-B/16, per language, on the same 50 concepts.

    python -m scripts.run_paired

Overlapping intervals are not a test of a difference (FINDINGS, Part I). This reads the per-concept ranks
that run_core wrote (results/<user>/core/ranks.csv), so no model runs. Comparisons, fixed before the
result: DINOv3-H against CLIP-B/16 for every language, word image against photos (7) and against the
English word image (6). Per comparison: difference of rank-1 shares, 95% paired bootstrap interval,
exact McNemar p, and Holm's adjustment over the 13. Writes results/<user>/core/paired.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_core import PAIRS
from src.compare import holm, paired_difference
from src.config import CORE_DIR, N_BOOT, SEED

A, B = "dinov3_h", "clip_b16"


def main() -> None:
    ranks = pd.read_csv(CORE_DIR / "ranks.csv")
    rows = []
    for q, c in PAIRS:
        pair = f"{q}_{c}"
        a, b = ranks[f"{A}_{pair}"].to_numpy() == 1, ranks[f"{B}_{pair}"].to_numpy() == 1
        rows.append({"a": A, "b": B, "pair": pair, "lang": q, "against": c, "n": len(a),
                     "top1_a": a.mean(), "top1_b": b.mean(), **paired_difference(a, b, N_BOOT, SEED)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.to_numpy())
    df.to_csv(CORE_DIR / "paired.csv", index=False, float_format="%.4f")
    print(f"{A} minus {B}, rank-1 share, same {len(ranks)} concepts (Holm over {len(df)} tests)")
    print(df[["pair", "top1_a", "top1_b", "diff", "ci_low", "ci_high", "a_only", "b_only", "p", "p_holm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {CORE_DIR / 'paired.csv'}")


if __name__ == "__main__":
    main()
