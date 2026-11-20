"""Result plots. See SPEC.md section 6.8."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_retrieval(df: pd.DataFrame, out_path: Path) -> None:
    sub = df[df["task_type"].isin(["retrieval", "purity"])]
    tasks = sorted(sub["task"].unique())
    models = sorted(sub["model"].unique()) if "model" in sub.columns else [None]

    fig, ax = plt.subplots(figsize=(max(6, len(tasks) * 1.2), 5))
    width = 0.8 / max(len(models), 1)
    for mi, model in enumerate(models):
        rows = sub[sub["model"] == model] if model is not None else sub
        scores = [rows[rows["task"] == t]["score"].mean() for t in tasks]
        xs = [i + mi * width for i in range(len(tasks))]
        ax.bar(xs, scores, width=width, label=str(model))

    chance_vals = [sub[sub["task"] == t]["chance_analytic"].mean() for t in tasks]
    for i, c in enumerate(chance_vals):
        ax.plot([i - 0.1, i + 0.8], [c, c], "k--", linewidth=1)

    ax.set_xticks([i + 0.4 for i in range(len(tasks))])
    ax.set_xticklabels(tasks, rotation=30, ha="right")
    ax.set_ylabel("score")
    ax.legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_visual_control(rows: list[dict], out_path: Path) -> None:
    headline = [r for r in rows if r["controls"] and "ssim" in r["controls"]]
    if not headline:
        headline = rows

    labels = [f"{r['x_def']}/{r['y_def']}" for r in headline]
    r_xy = [r["r_xy"] for r in headline]
    r_xy_z = [r["r_xy_given_z"] for r in headline]

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.0), 5))
    xs = range(len(labels))
    ax.bar([x - 0.2 for x in xs], r_xy, width=0.4, label="r_xy (raw)")
    ax.bar([x + 0.2 for x in xs], r_xy_z, width=0.4, label="r_xy.z (controlled)")
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("partial Spearman correlation")
    ax.legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
