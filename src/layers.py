"""SPEC Part II D2: rank-1 share of word image -> photos at every transformer block (ADR-ZL01, ADR-ZL09).

Scoring is Part I's at each block: centered cosine, the 50 concepts as candidates, rank-1 share with a 95%
bootstrap interval (`src.vlm.layer_rows`). `block` is 1-based: block L equals Part I's embedding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.vlm import layer_rows

COLUMNS = ["model", "block", "pair", "top1", "lang", "against", "n", "ci_low", "ci_high", "median_rank"]
ONSET_COLUMNS = ["model", "lang", "onset_block", "onset_rel", "block_at_0.5"]
CHANCE = 0.02
TOL = 0.005


def block_rows(model: str, E: dict[str, np.ndarray], pairs) -> list[dict]:
    """E: name -> (n, L, D). pairs: (query, candidate) names. One row per pair x block, columns COLUMNS."""
    rows = []
    for q, c in pairs:
        for r in layer_rows(E[q], E[c], n_perm=0):
            rows.append({"model": model, "block": r["layer"] + 1, "pair": f"{q}_{c}", "top1": r["top1"],
                         "lang": q, "against": c, "n": r["n"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                         "median_rank": r["median_rank"]})
    return rows


def check_last_block(rows: pd.DataFrame, metrics: pd.DataFrame, tol: float = TOL) -> list[str]:
    """Rows at each model's last block against metrics.csv's centered top1; one message per mismatch."""
    core = metrics[metrics.variant == "centered"].set_index(["model", "pair"]).top1
    last = rows[rows.block == rows.groupby("model").block.transform("max")]
    out = []
    for r in last.itertuples():
        ref = core.get((r.model, r.pair))
        if ref is None:
            out.append(f"{r.model} {r.pair}: not in metrics.csv")
        elif abs(r.top1 - ref) > tol:
            out.append(f"{r.model} {r.pair} block {r.block}: top1 {r.top1:.4f} vs metrics.csv {ref:.4f}")
    return out


def onset(blocks, top1, ci_low, n_blocks: int, chance: float = CHANCE) -> dict:
    """onset_block: first block whose ci_low > chance and stays > chance at every later block (NaN = not
    above); None if the last block is not above. block_at_0.5: first block with top1 >= 0.5, else None."""
    order = np.argsort(np.asarray(blocks))
    b = np.asarray(blocks)[order]
    lo = np.nan_to_num(np.asarray(ci_low, dtype=float)[order], nan=-np.inf)
    t = np.nan_to_num(np.asarray(top1, dtype=float)[order], nan=-np.inf)
    above = lo > chance
    onset_block = None
    if above[-1]:
        i = len(above) - 1
        while i > 0 and above[i - 1]:
            i -= 1
        onset_block = int(b[i])
    hit = np.flatnonzero(t >= 0.5)
    return {"onset_block": onset_block,
            "onset_rel": None if onset_block is None else round(onset_block / n_blocks, 4),
            "block_at_0.5": int(b[hit[0]]) if len(hit) else None}


def onset_table(df: pd.DataFrame, n_blocks: dict[str, int], block_col: str = "block") -> pd.DataFrame:
    """df: one row per model x lang x block with top1, ci_low. n_blocks: model -> depth used for onset_rel."""
    rows = []
    for (model, lang), g in df.groupby(["model", "lang"], sort=False):
        rows.append({"model": model, "lang": lang,
                     **onset(g[block_col].to_numpy(), g.top1.to_numpy(), g.ci_low.to_numpy(), n_blocks[model])})
    return pd.DataFrame(rows, columns=ONSET_COLUMNS).astype({"onset_block": "Int64", "block_at_0.5": "Int64"})


PLOT_LANGS = {"en": ("English", "C0"), "es": ("Spanish", "C1"), "ru": ("Russian", "C2"), "zh": ("Mandarin", "C3")}


def plot_layers(panels: list[tuple[str, pd.DataFrame, int]], path, block_col: str = "block") -> None:
    """panels: (title, rows with lang/top1/ci_low/ci_high, depth). x = block / depth."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.2), sharey=True)
    for ax, (title, df, depth) in zip(np.atleast_1d(axes), panels):
        for lang, (name, colour) in PLOT_LANGS.items():
            g = df[df.lang == lang].sort_values(block_col)
            if g.empty:
                continue
            x = g[block_col].to_numpy() / depth
            ax.plot(x, g.top1, color=colour, label=name, lw=1.8)
            ax.fill_between(x, g.ci_low, g.ci_high, color=colour, alpha=0.15, lw=0)
        ax.axhline(CHANCE, color="grey", ls=":", lw=1.2, label="chance (0.02)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("relative depth (block / number of blocks)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("word image → photos: rank-1 share (n = 50)")
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=9)
    fig.text(0.5, -0.02, "Qwen's layer 0 comes after its own vision tower; DINOv3-H and CLIP start from raw "
             "patches. Shaded: 95% bootstrap interval over concepts.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)

