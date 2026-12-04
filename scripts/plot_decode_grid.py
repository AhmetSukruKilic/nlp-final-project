"""Report figure: pictures Stable unCLIP draws from DINOv3-H vectors, for a few concepts in all languages.

Columns: the average photo representation (baseline), then its word image in each of the seven languages. Frame:
green when ConvNeXt-Tiny (restricted to the 50 concepts) sees the word's own concept, red when it sees the
concept DINOv3-H picked at rank 1, grey for neither. Reads results/uffe0520/core/nn_decode_dinov3_h.csv and
the single pictures under <pictures>/generated/dinov3_h/nn_decode/ (gitignored, so pass --root to a
checkout that has them). Writes overleaf/figures/decode_grid.png.

    .venv/bin/python -m scripts.plot_decode_grid --root <checkout with the pictures>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORE = Path("results") / "uffe0520" / "core"
TABLE = ROOT / CORE / "nn_decode_dinov3_h.csv"
OUT = ROOT / "overleaf" / "figures" / "decode_grid.png"

CONCEPTS = ["lemon", "bathtub", "bell", "wool"]
COLUMNS = [("photo", "average photo"), ("en", "English"), ("es", "Spanish"), ("fr", "French"),
           ("ru", "Russian"), ("ar", "Arabic"), ("ja", "Japanese"), ("zh", "Mandarin")]
FRAME = {"true": "#2ca02c", "pick": "#d62728", "neither": "#999999"}


def load_rows(table: Path) -> dict[tuple[str, str], pd.Series]:
    if not table.exists():
        raise FileNotFoundError(f"missing {table}")
    t = pd.read_csv(table)
    rows = {(r.lang, r.word): r for r in t.itertuples()}
    missing = [(l, c) for c in CONCEPTS for l, _ in COLUMNS if (l, c) not in rows]
    if missing:
        raise ValueError(f"no decoded picture listed for {missing}")
    return rows


def draw(rows: dict, pictures: Path, out: Path) -> None:
    fig, axes = plt.subplots(len(CONCEPTS), len(COLUMNS), figsize=(len(COLUMNS) * 1.15, len(CONCEPTS) * 1.2))
    for i, concept in enumerate(CONCEPTS):
        for j, (lang, name) in enumerate(COLUMNS):
            r = rows[(lang, concept)]
            path = pictures / CORE / r.picture
            if not path.exists():
                raise FileNotFoundError(f"missing picture {path}")
            ax = axes[i, j]
            ax.imshow(Image.open(path).convert("RGB").resize((256, 256)))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(FRAME[r.outcome]); s.set_linewidth(3)
            if i == 0:
                ax.set_title(name, fontsize=8)
            if j == 0:
                ax.set_ylabel(concept, fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT, help="checkout that holds the generated pictures")
    args = p.parse_args()
    draw(load_rows(TABLE), args.root, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
