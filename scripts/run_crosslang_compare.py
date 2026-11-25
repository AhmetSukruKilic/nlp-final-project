"""SPEC X, the comparison (ADR-XL10, ADR-XL14): along the text path (Qwen2.5-VL-3B) and the picture path
(DINOv3-H, bridge, Stable unCLIP), where does cross-language agreement appear, and where is it lost?
Reads the family CSVs only; scores nothing new.

    python -m scripts.run_crosslang_compare

Steps, in ADR-XL10 order (route pixels, read-out last wherever a choice exists):

    text     S0, S1, S2 (C05) -> LM best layer, LM layer 36 (C04) -> state layer 36, prob (C06) -> reply (C06)
    picture  dino (= DINOv3-H final, C07) -> bridge (C07) -> picture (C08) -> label (C08)

References (rows with path "reference"): untrained ViT-B and CLIP-B/16 final (C03), and each language's
words against the photo-mean decodes (lang_b = photo, 7 rows) at dino, bridge (C07) and picture (C08).
Groups: all 21 pairs (42 ordered rows, 21 agreement rows), clean (ru, ar, ja, zh with en: 8 and 4), latin
(en-es, en-fr, es-fr: 6 and 3). Every step is required (ADR-XL14): if one has no rows, the run stops with
exit 1 naming the step and the task that makes it, and writes nothing.

Reads results/<user>/core/: crosslang_embeddings.csv, crosslang_text.csv, crosslang_pictures.csv,
crosslang_reply_agreement.csv, crosslang_label_agreement.csv.
Writes results/<user>/core/crosslang_flow.csv and crosslang_flow.png.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import CORE_DIR
from src.crosslang import CLEAN_PAIRS, LANGS, LOOKALIKE_PAIRS, PAIRS, best_layer

FILES = {"embed": "crosslang_embeddings.csv", "text": "crosslang_text.csv", "pictures": "crosslang_pictures.csv",
         "reply": "crosslang_reply_agreement.csv", "label": "crosslang_label_agreement.csv"}
QWEN, DINO = "qwen25_vl_3b", "dinov3_h"
LM_LAST = 36
GROUPS = {"all": None, "clean": CLEAN_PAIRS, "latin": LOOKALIKE_PAIRS[:3]}  # each pair = both directions
FLOW_COLUMNS = ("path", "step", "order", "group", "n_rows", "top1", "gap", "cos_same", "cos_diff", "ci_low_mean",
                "ci_high_mean", "same", "chance_same", "drop")
ORDERED = {(a, b) for x, y in PAIRS for a, b in ((x, y), (y, x))}  # the 42 ordered pairs
COLORS = {"all": "#1f77b4", "clean": "#d62728", "latin": "#2ca02c"}
GROUP_TEXT = {"all": "all 21 pairs", "clean": "clean (ru, ar, ja, zh with en)", "latin": "Latin (en-es, en-fr, es-fr)"}


@dataclass
class Step:
    """One step: the family rows it reads (source file, column values) and how they are checked.
    kind: "vector" = the 42 ordered language-pair rows, "agreement" = the 21 rows of an agreement table,
    "photo" = the 7 rows lang -> photo."""
    path: str
    name: str
    label: str
    task: str
    source: str
    where: dict = field(default_factory=dict)
    kind: str = "vector"


def steps(best: int | None) -> list[Step]:
    pix = {"route": "pixels"}
    lm = {"model": QWEN, "stage": "LM", "readout": "last", **pix}
    return [
        Step("text", "S0", "S0\npatch embed", "C05", "embed", {"model": QWEN, "stage": "S0", **pix}),
        Step("text", "S1", "S1\nViT", "C05", "embed", {"model": QWEN, "stage": "S1", **pix}),
        Step("text", "S2", "S2\nmerger", "C05", "embed", {"model": QWEN, "stage": "S2", **pix}),
        Step("text", "LM_best", f"LM best\n(layer {best})", "C04", "embed",
             {**lm, "layer": -1 if best is None else best}),
        Step("text", "LM_L36", f"LM\nlayer {LM_LAST}", "C04", "embed", {**lm, "layer": LM_LAST}),
        Step("text", "state_L36", f"state\nlayer {LM_LAST}", "C06", "text",
             {"model": QWEN, "stage": "state", "readout": "last", "layer": LM_LAST, **pix}),
        Step("text", "prob", "prob\nnext token", "C06", "text",
             {"model": QWEN, "stage": "prob", "readout": "last", **pix}),
        Step("text", "reply", "same reply", "C06", "reply", kind="agreement"),
        Step("picture", "dino", "dino\n(= final)", "C07", "pictures", {"model": DINO, "stage": "dino", **pix}),
        Step("picture", "bridge", "bridge", "C07", "pictures", {"model": DINO, "stage": "bridge", **pix}),
        Step("picture", "picture", "picture", "C08", "pictures", {"model": DINO, "stage": "picture", **pix}),
        Step("picture", "label", "same label", "C08", "label", kind="agreement"),
        Step("reference", "untrained_vitb_final", "untrained\nViT-B final", "C03", "embed",
             {"model": "untrained_vitb", "stage": "final", **pix}),
        Step("reference", "clip_b16_final", "CLIP-B/16\nfinal", "C03", "embed",
             {"model": "clip_b16", "stage": "final", **pix}),
        *[Step("reference", f"photo_{s}", s, task, "pictures", {"model": DINO, "stage": s, **pix}, kind="photo")
          for s, task in (("dino", "C07"), ("bridge", "C07"), ("picture", "C08"))],
    ]


def load() -> dict[str, pd.DataFrame | None]:
    return {key: pd.read_csv(CORE_DIR / name) if (CORE_DIR / name).exists() else None for key, name in FILES.items()}


def lm_best(frames: dict) -> int | None:
    """ADR-XL04 via src.crosslang.best_layer on the Qwen LM rows; None when there are none."""
    e = frames["embed"]
    if e is None:
        return None
    try:
        return best_layer(e[(e.model == QWEN) & (e.stage == "LM")])
    except ValueError:
        return None


def select(frames: dict, step: Step) -> tuple[pd.DataFrame | None, str | None]:
    """The step's rows and, if they are not exactly what the step needs, what is wrong."""
    df = frames[step.source]
    if df is None:
        return None, f"{FILES[step.source]} does not exist"
    keep = np.ones(len(df), dtype=bool)
    for col, value in step.where.items():
        keep &= (df[col] == value).to_numpy()
    rows = df[keep]
    if step.kind == "photo":
        rows = rows[rows.lang_b == "photo"]
        need, got = {(lang, "photo") for lang in LANGS}, list(zip(rows.lang_a, rows.lang_b))
    elif step.kind == "agreement":
        need, got = set(PAIRS), list(zip(rows.lang_a, rows.lang_b))
    else:
        rows = rows[rows.lang_b.isin(LANGS)]
        need, got = ORDERED, list(zip(rows.lang_a, rows.lang_b))
    if not got:
        return None, f"no rows in {FILES[step.source]} with {step.where or 'the 21 pairs'}"
    if len(got) != len(need) or set(got) != need:
        return None, f"{len(got)} rows in {FILES[step.source]}, need each of the {len(need)} pairs once"
    value = "same" if step.kind == "agreement" else "top1"
    if rows[value].isna().any():
        return None, f"{int(rows[value].isna().sum())} rows with no {value}"
    return rows, None


def in_group(rows: pd.DataFrame, pairs) -> np.ndarray:
    if pairs is None:
        return np.ones(len(rows), dtype=bool)
    keys = {frozenset(p) for p in pairs}
    return np.array([frozenset(ab) in keys for ab in zip(rows.lang_a, rows.lang_b)], dtype=bool)


def aggregate(step: Step, order: int, rows: pd.DataFrame) -> list[dict]:
    """One row per pair group (photo references: group all only, the 7 rows have no pair)."""
    out = []
    for group, pairs in GROUPS.items():
        if step.kind == "photo" and pairs is not None:
            continue
        g = rows[in_group(rows, pairs)]
        row = {"path": step.path, "step": step.name, "order": order, "group": group, "n_rows": len(g),
               "ci_low_mean": g.ci_low.mean(), "ci_high_mean": g.ci_high.mean()}
        if step.kind == "agreement":
            row.update(same=g.same.mean(), chance_same=g.chance_same.mean())
        else:
            row.update(top1=g.top1.mean(), gap=g.gap.mean(), cos_same=g.cos_same.mean(), cos_diff=g.cos_diff.mean())
        out.append(row)
    return out


def flow_table(chosen: list[tuple[Step, pd.DataFrame]]) -> pd.DataFrame:
    rows, order = [], {}
    for step, picked in chosen:
        order[step.path] = order.get(step.path, 0) + 1
        rows += aggregate(step, order[step.path], picked)
    df = pd.DataFrame(rows, columns=FLOW_COLUMNS)
    # drop: change in mean top1 from the previous step of the same path and group (negative = agreement lost)
    vector = df.path.isin(["text", "picture"]) & df.top1.notna()
    df.loc[vector, "drop"] = df[vector].sort_values("order").groupby(["path", "group"]).top1.diff()
    return df


def plot_flow(flow: pd.DataFrame, labels: dict[str, str], out_path) -> None:
    """2 x 2 (ADR-XL14): columns = text path, picture path; top = vector steps, bottom = the categorical step."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = Figure(figsize=(16, 10))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [3, 2]})
    ref = flow[flow.path == "reference"]
    for col, (path, title, cat_title) in enumerate((
            ("text", "Text path: Qwen2.5-VL-3B, word image to reply", "same normalized reply"),
            ("picture", "Picture path: DINOv3-H, bridge, Stable unCLIP", "same ConvNeXt label (among the 50)"))):
        ax = axes[0, col]
        d = flow[(flow.path == path) & flow.top1.notna()].sort_values("order")
        names = list(dict.fromkeys(d.step))
        x = {name: i for i, name in enumerate(names)}
        for r, ref_step in enumerate(("untrained_vitb_final", "clip_b16_final")):
            for group in GROUPS:
                v = ref[(ref.step == ref_step) & (ref.group == group)].top1.item()
                ax.plot(r - 2, v, marker="s", ms=7, ls="none", color=COLORS[group], mfc="white")
        for group in GROUPS:
            g = d[d.group == group]
            xs = [x[s] for s in g.step]
            ax.plot(xs, g.top1, color=COLORS[group], marker="o", lw=2, label=GROUP_TEXT[group])
            ax.fill_between(xs, g.ci_low_mean, g.ci_high_mean, color=COLORS[group], alpha=0.12, lw=0)
        if path == "picture":
            p = ref[ref.step.str.startswith("photo_")]
            ax.plot([x[s.removeprefix("photo_")] for s in p.step], p.top1, color="black", ls="--", marker="D", ms=5,
                    mfc="white", label="words vs photo-mean decodes (7 rows)")
        ax.axhline(0.02, color="grey", ls="--", lw=1)
        ax.axvline(-0.5, color="#bbbbbb", lw=1)
        ax.set_xticks([-2, -1, *x.values()], [labels["untrained_vitb_final"], labels["clip_b16_final"],
                                              *[labels[s] for s in names]], fontsize=9)
        ax.set_xlim(-2.5, len(names) - 0.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("mean rank-1 share, A -> B")
        ax.set_title(title, fontsize=12)
        handles, _ = ax.get_legend_handles_labels()
        handles += [Patch(color="grey", alpha=0.25, label="mean of row intervals (not an interval of the mean)"),
                    Line2D([], [], color="grey", ls="--", label="chance 0.02"),
                    Line2D([], [], color="grey", marker="s", mfc="white", ls="none",
                           label="references (left of the line)")]
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")

        ax = axes[1, col]
        c = flow[(flow.path == path) & flow.same.notna()]
        for i, group in enumerate(GROUPS):
            g = c[c.group == group].iloc[0]
            ax.vlines(i, g.ci_low_mean, g.ci_high_mean, color=COLORS[group], lw=1, alpha=0.6)
            ax.plot(i, g.same, marker="o", ms=10, color=COLORS[group], ls="none")
            ax.plot(i + 0.15, g.chance_same, marker="x", ms=9, mew=2, color="grey", ls="none")
        ax.set_xticks(range(len(GROUPS)), [f"{GROUP_TEXT[g]}\n({c[c.group == g].n_rows.item()} pairs)" for g in GROUPS],
                      fontsize=9)
        ax.set_xlim(-0.5, len(GROUPS) - 0.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("share of concepts, same output")
        ax.set_title(f"{path} path, last step: {cat_title}", fontsize=11)
        ax.legend(handles=[Line2D([], [], color="black", marker="o", ls="none", label="same (mean over pairs)"),
                           Line2D([], [], color="grey", marker="x", mew=2, ls="none",
                                  label="chance_same (shuffled concepts)"),
                           Line2D([], [], color="black", lw=1, label="mean of row intervals")],
                  frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Where cross-language agreement appears or disappears (route pixels, read-out last; 50 concepts, "
                 "7 languages)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    frames = load()
    best = lm_best(frames)
    chosen, missing = [], []
    for step in steps(best):
        rows, problem = select(frames, step)
        if step.name == "LM_best" and best is None:
            problem = "no Qwen LM rows with a top1 at every row (route pixels, read-out last)"
        if problem:
            missing.append(f"{step.path} step {step.name}: {problem}; made by {step.task}")
        else:
            chosen.append((step, rows))
    if missing:
        sys.exit("Not every step of ADR-XL10 has its rows (ADR-XL14); nothing written.\n  " + "\n  ".join(missing))

    labels = {step.name: step.label for step in steps(best)}
    flow = flow_table(chosen)
    flow.to_csv(CORE_DIR / "crosslang_flow.csv", index=False)
    plot_flow(flow, labels, CORE_DIR / "crosslang_flow.png")

    e, p = frames["embed"], frames["pictures"]
    final = e[(e.model == DINO) & (e.stage == "final") & (e.route == "pixels")].set_index(["lang_a", "lang_b"]).top1
    dino = p[(p.stage == "dino") & (p.lang_b != "photo")].set_index(["lang_a", "lang_b"]).top1
    if len(final) == 42:
        print(f"dino vs DINOv3-H final (should be equal): max |top1 difference| {(dino - final).abs().max():.2e}")
    print(f"LM best layer (ADR-XL04): {best}")
    vec = flow[flow.path.isin(["text", "picture"])]
    print(vec.pivot_table(index=["path", "order", "step"], columns="group", values=["top1", "same"], sort=False)
          .round(3).to_string())
    for path in ("text", "picture"):
        g = vec[(vec.path == path) & (vec.group == "clean") & vec["drop"].notna()]
        worst = g.loc[g["drop"].idxmin()]
        print(f"{path} path, clean group: largest drop {worst['drop']:.3f} into step {worst.step}")
    print(f"wrote {CORE_DIR / 'crosslang_flow.csv'} ({len(flow)} rows) and crosslang_flow.png")


if __name__ == "__main__":
    main()
