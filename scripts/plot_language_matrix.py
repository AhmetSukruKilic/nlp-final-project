"""Report figure: how often a word image finds the same concept's word image in another language.

Rank-1 share of word image (row language) against the 50 word images of the column language, for
DINOv3-H, CLIP-B/16 and Qwen2.5-VL-3B (last token, final layer 36). Reads
results/k3ngi-b/core/crosslang_embeddings.csv. Writes overleaf/figures/language_matrix.png.

    .venv/bin/python -m scripts.plot_language_matrix
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "k3ngi-b" / "core" / "crosslang_embeddings.csv"
OUT = ROOT / "overleaf" / "figures" / "language_matrix.png"
LANGS = ["en", "es", "fr", "ru", "ar", "ja", "zh"]
QWEN_LAYER = 36
PANELS = [("dinov3_h", "DINOv3-H"), ("clip_b16", "CLIP-B/16"), ("qwen25_vl_3b", "Qwen2.5-VL-3B (layer 36)")]


def matrix(t: pd.DataFrame, model: str) -> np.ndarray:
    rows = t[(t.output == "embedding") & (t.model == model) & (t.route == "pixels")]
    if model.startswith("qwen"):
        rows = rows[(rows.stage == "LM") & (rows.readout == "last") & (rows.layer == QWEN_LAYER)]
    else:
        rows = rows[rows.stage == "final"]
    m = rows.pivot_table(index="lang_a", columns="lang_b", values="top1").reindex(index=LANGS, columns=LANGS)
    if m.isna().sum().sum() != len(LANGS):  # only the diagonal should be empty
        raise ValueError(f"incomplete language matrix for {model}")
    return m.to_numpy()


def main() -> None:
    if not TABLE.exists():
        raise FileNotFoundError(f"missing {TABLE}")
    t = pd.read_csv(TABLE)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 3.4))
    for ax, (model, name) in zip(axes, PANELS):
        m = matrix(t, model)
        im = ax.imshow(np.nan_to_num(m, nan=0), vmin=0, vmax=1, cmap="viridis")
        for i in range(len(LANGS)):
            for j in range(len(LANGS)):
                if i != j:
                    ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6,
                            color="white" if m[i, j] < 0.5 else "black")
        ax.set_xticks(range(len(LANGS)), LANGS, fontsize=8)
        ax.set_yticks(range(len(LANGS)), LANGS, fontsize=8)
        ax.set_title(name, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="rank-1 share")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
