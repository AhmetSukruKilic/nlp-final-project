"""Paired tests between the three vision models, within each language, word image against photos.

    python -m scripts.run_paired_by_language

For each of the 7 languages: DINOv3-H vs CLIP-B/16, DINOv3-H vs untrained ViT-B and CLIP-B/16 vs untrained
ViT-B on the same 50 objects. Per comparison: difference of rank-1 shares, 95% paired bootstrap interval and
exact McNemar p. Holm's adjustment is applied within each language (a family of 3), because the question is
which model reads that language best. Reads the per-object ranks from results/ahmetsukrukilic/core/ranks.csv
(no model runs) and writes <CORE_DIR>/paired_by_language.csv.
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from src.compare import holm, paired_difference
from src.config import CORE_DIR, N_BOOT, ROOT, SEED

RANKS = ROOT / "results" / "ahmetsukrukilic" / "core" / "ranks.csv"
MODELS = ("dinov3_h", "clip_b16", "untrained_vitb")
LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")


def main() -> None:
    if not RANKS.exists():
        raise FileNotFoundError(f"missing {RANKS}")
    ranks = pd.read_csv(RANKS)
    rows = []
    for lang in LANGS:
        block = []
        for a_name, b_name in combinations(MODELS, 2):
            a = ranks[f"{a_name}_{lang}_photo"].to_numpy() == 1
            b = ranks[f"{b_name}_{lang}_photo"].to_numpy() == 1
            block.append({"lang": lang, "a": a_name, "b": b_name, "n": len(a), "top1_a": a.mean(),
                          "top1_b": b.mean(), **paired_difference(a, b, N_BOOT, SEED)})
        adjusted = holm([r["p"] for r in block])
        rows += [{**r, "p_holm": float(p)} for r, p in zip(block, adjusted)]
    df = pd.DataFrame(rows)
    out = CORE_DIR / "paired_by_language.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(df[["lang", "a", "b", "top1_a", "top1_b", "diff", "ci_low", "ci_high", "a_only", "b_only", "p",
              "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
