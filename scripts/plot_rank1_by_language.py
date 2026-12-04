"""Report figure: rank-1 share of word image against photo means, per language and vision model.

Same data as the "Rank-1 accuracy by language" slide, drawn with matplotlib for the report, plus
Qwen2.5-VL-3B. Vision models: results/ahmetsukrukilic/core/metrics.csv (centered rows). Qwen2.5-VL:
results/uffe0520/core/vlm_layers.csv, word image to photos, last-token read-out at the final layer (36),
the seven-language run. Writes overleaf/figures/rank1_by_language.png.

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
VLM_LAYERS = ROOT / "results" / "uffe0520" / "core" / "vlm_layers.csv"
QWEN_LAYER = 36
QWEN = "qwen25_vl_3b"
OUT = ROOT / "overleaf" / "figures" / "rank1_by_language.png"

LANGS = [("en", "English"), ("es", "Spanish"), ("fr", "French"), ("ru", "Russian"),
         ("ar", "Arabic"), ("ja", "Japanese"), ("zh", "Mandarin")]
# Default matplotlib colours (C0, C1, ...), in this order.
MODELS = [("dinov3_h", "DINOv3-H"),
          ("clip_b16", "CLIP-B/16"),
          ("untrained_vitb", "Untrained ViT-B"),
          (QWEN, "Qwen2.5-VL-3B")]
CHANCE = 1 / 50
BAR_WIDTH = 0.2


def load_scores(path: Path) -> pd.DataFrame:
    """Rank-1 share per (model, language) for word image against photo means, centered."""
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    m = pd.read_csv(path)
    rows = m[(m["against"] == "photo") & (m["variant"] == "centered")]
    table = rows.pivot(index="model", columns="lang", values="top1")
    if not VLM_LAYERS.exists():
        raise FileNotFoundError(f"missing {VLM_LAYERS}")
    v = pd.read_csv(VLM_LAYERS)
    q = v[(v["pair"] == "pixels_photo") & (v["readout"] == "last") & (v["layer"] == QWEN_LAYER)]
    table.loc[QWEN] = q.set_index("lang")["top1"]
    missing = {k for k, _ in MODELS} - set(table.index) or {k for k, _ in LANGS} - set(table.columns)
    if missing:
        raise ValueError(f"no word-to-photo rows for {sorted(missing)}")
    if table.loc[[k for k, _ in MODELS], [k for k, _ in LANGS]].isna().any().any():
        raise ValueError("a model has no score for some language")
    return table


def draw(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(LANGS))
    offset = (len(MODELS) - 1) / 2
    for k, (model, name) in enumerate(MODELS):
        values = [table.loc[model, lang] for lang, _ in LANGS]
        pos = x + (k - offset) * BAR_WIDTH
        ax.bar(pos, values, BAR_WIDTH, color=f"C{k}", label=name, zorder=2)
        for px, v in zip(pos, values):
            ax.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    ax.axhline(CHANCE, color="black", linestyle="--", linewidth=1, zorder=3, label=f"chance ({CHANCE:.2f})")
    ax.set_xticks(x, [name for _, name in LANGS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("rank-1 share")
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    draw(load_scores(METRICS), OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
