"""Report figure: rank-1 share of word image against photo means, per language and vision model.

Same data and look as the "Rank-1 accuracy by language" slide, drawn with matplotlib for the report.
Reads results/ahmetsukrukilic/core/metrics.csv (centered rows) and writes
overleaf/figures/rank1_by_language.png.

    .venv/bin/python -m scripts.plot_rank1_by_language
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "ahmetsukrukilic" / "core" / "metrics.csv"
OUT = ROOT / "overleaf" / "figures" / "rank1_by_language.png"

LANGS = [("en", "English"), ("es", "Spanish"), ("fr", "French"), ("ru", "Russian"),
         ("ar", "Arabic"), ("ja", "Japanese"), ("zh", "Mandarin")]
# Colours from the slide deck (site/slides_template.html).
MODELS = [("clip_b16", "CLIP-B/16", "#7fa0e6"),
          ("dinov3_h", "DINOv3-H", "#3d5fa8"),
          ("untrained_vitb", "Untrained ViT-B", "#8c95a8")]
CHANCE = 1 / 50
CHANCE_COLOUR = "#b4493b"
BAR_WIDTH = 0.26


def load_scores(path: Path) -> pd.DataFrame:
    """Rank-1 share per (model, language) for word image against photo means, centered."""
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    m = pd.read_csv(path)
    rows = m[(m["against"] == "photo") & (m["variant"] == "centered")]
    table = rows.pivot(index="model", columns="lang", values="top1")
    missing = {k for k, _, _ in MODELS} - set(table.index) or {k for k, _ in LANGS} - set(table.columns)
    if missing:
        raise ValueError(f"metrics.csv has no word-to-photo rows for {sorted(missing)}")
    return table


def draw(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(LANGS))
    for k, (model, name, colour) in enumerate(MODELS):
        values = [table.loc[model, lang] for lang, _ in LANGS]
        pos = x + (k - 1) * BAR_WIDTH
        ax.bar(pos, values, BAR_WIDTH, color=colour, label=name, zorder=2)
        for px, v in zip(pos, values):
            ax.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#14213d")
    ax.axhline(CHANCE, color=CHANCE_COLOUR, linestyle="--", linewidth=1, zorder=3, label=f"chance ({CHANCE:.2f})")
    ax.set_xticks(x, [name for _, name in LANGS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("rank-1 share")
    ax.yaxis.grid(True, color="#e6eaf2", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    draw(load_scores(METRICS), OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
