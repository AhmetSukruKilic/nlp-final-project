"""Cross-language agreement of embeddings (SPEC section X, family 1): for one concept, are the embeddings of
its 7 language versions close to each other? Reads saved arrays only, runs no model.

    python -m scripts.run_crosslang_embed                          # every source whose input exists
    python -m scripts.run_crosslang_embed --sources partI qwen_lm  # only these sources

Sources (SOURCES):
    partI        DINOv3-H, CLIP-B/16 and untrained ViT-B word images, from
                 results/<user>/embeddings/core_<model>.npz (python -m scripts.run_core); required
    qwen_lm      Qwen2.5-VL-3B LM layers 0-36, read-outs last and mean, routes pixels, text, pixels_text
    qwen_stages  Qwen2.5-VL-3B vision stages S0, S1, S2 of the word images
Both Qwen sources read results/<user>/embeddings/qwen_states_qwen25_vl_3b.npz (python -m
scripts.run_qwen_states, C11; or the team-drive copy, sha256 in results/<user>/core/qwen_states_meta.json).
partI is required: a missing npz stops the run. The Qwen sources are skipped when their npz is missing,
unless named in --sources.

Writes results/<user>/core/: crosslang_embeddings.csv, crosslang_embeddings_lookalike.csv (the outputs
scored in this run replace their old rows; rows of sources not run are kept, see merge_rows),
crosslang/heatmap_embedding_<model>_<route>_<stage>[_L<layer>].png (one per output without layers;
for qwen_lm the three routes, read-out last, at layer 36 and at the best layer, ADR-XL04),
crosslang/qwen_lm_layers.png. All of it is committed; only the npz it reads (results/<user>/embeddings/)
is gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST
from src.crosslang import (CLEAN_PAIRS, COLUMNS, LANGS, LOOKALIKE_PAIRS, best_layer, lookalike_rows, pair_rows,
                           pair_rows_cross, plot_heatmap)
from src.qwen_states import VISION_STAGES
from src.vlm import READOUTS, VLM_KEY

PART_I_MODELS = ("dinov3_h", "clip_b16", "untrained_vitb")
QWEN_NPZ = f"qwen_states_{VLM_KEY}.npz"  # the file scripts/run_qwen_states.py writes (its NPZ)
LM_ROUTES = ("pixels", "text", "pixels_text")
TAGS = ("output", "model", "route", "readout", "stage")
LOOKALIKE_COLUMNS = (*TAGS, "layer", "lang_a", "lang_b", "group", "n", "top1_ab", "top1_ba", "cos_same")
REQUIRED = ("partI",)
# Pair groups (ADR-XL10); each pair stands for both directions.
GROUPS = {"all": None, "clean": CLEAN_PAIRS, "Latin": LOOKALIKE_PAIRS[:3]}
GROUP_COLORS = {"all": "#333333", "clean": "#1f77b4", "Latin": "#ff7f0e"}


class MissingInput(Exception):
    """A source's input file does not exist; the message says which command makes it."""


@dataclass
class Unit:
    """One scored output: E (language -> (50, D) or (50, layers, D)) for pair_rows, or Q and C for
    pair_rows_cross (route pixels_text). The tags go into every row."""
    model: str
    route: str
    stage: str
    readout: str = ""
    E: dict | None = None
    Q: dict | None = None
    C: dict | None = None

    def tags(self) -> dict:
        return {"output": "embedding", "model": self.model, "route": self.route, "readout": self.readout,
                "stage": self.stage}


def load_part_i(words: list[str]) -> list[Unit]:
    """One unit per Part I model: its 7 word-image embeddings, (50, D) each."""
    units = []
    for model in PART_I_MODELS:
        path = EMBEDDINGS_DIR / f"core_{model}.npz"
        if not path.exists():
            raise MissingInput(f"{path} missing; run: python -m scripts.run_core --models {model}")
        with np.load(path) as z:
            if list(z["words"]) != words:
                raise ValueError(f"{path} does not match the photo manifest; rerun scripts.run_core")
            units.append(Unit(model=model, route="pixels", stage="final", E={lang: z[lang] for lang in LANGS}))
    return units


def load_qwen(words: list[str], keys: list[str]) -> dict[str, np.ndarray]:
    """The named arrays of C11's npz (frozen keys, ADR-XL11/XL12), after checking the word order."""
    path = EMBEDDINGS_DIR / QWEN_NPZ
    if not path.exists():
        raise MissingInput(f"{path} missing; run: python -m scripts.run_qwen_states (C11), or copy the team-drive "
                           "npz there and check its sha256 against results/<user>/core/qwen_states_meta.json")
    with np.load(path) as z:
        if list(z["words"]) != words:
            raise ValueError(f"{path} does not match the photo manifest; rerun scripts.run_qwen_states")
        return {k: z[k] for k in keys}


def load_qwen_lm(words: list[str]) -> list[Unit]:
    """Per read-out: word images (pixels) and typed words (text) of the 7 languages, (50, 37, 2048) each,
    scored within a route, and pixels_text: word images of A as queries against typed words of B."""
    H = load_qwen(words, [f"{r}__{route}_{lang}" for r in READOUTS for route in ("pixels", "text") for lang in LANGS])
    units = []
    for r in READOUTS:
        pixels = {lang: H[f"{r}__pixels_{lang}"] for lang in LANGS}
        text = {lang: H[f"{r}__text_{lang}"] for lang in LANGS}
        units += [Unit(model=VLM_KEY, route="pixels", stage="LM", readout=r, E=pixels),
                  Unit(model=VLM_KEY, route="text", stage="LM", readout=r, E=text),
                  Unit(model=VLM_KEY, route="pixels_text", stage="LM", readout=r, Q=pixels, C=text)]
    return units


def load_qwen_stages(words: list[str]) -> list[Unit]:
    """One unit per vision stage: the word images' mean-pooled S0, S1 (1280-d) or S2 (2048-d), (50, D)."""
    H = load_qwen(words, [f"{s}__pixels_{lang}" for s in VISION_STAGES for lang in LANGS])
    return [Unit(model=VLM_KEY, route="pixels", stage=s, E={lang: H[f"{s}__pixels_{lang}"] for lang in LANGS})
            for s in VISION_STAGES]


def in_group(df: pd.DataFrame, pairs) -> pd.Series:
    """Rows whose two languages form one of the pairs (either direction); all language-pair rows for None."""
    langs = df.lang_a.isin(LANGS) & df.lang_b.isin(LANGS)
    if pairs is None:
        return langs
    wanted = {frozenset(p) for p in pairs}
    return langs & pd.Series([frozenset(p) in wanted for p in zip(df.lang_a, df.lang_b)], index=df.index)


def group_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean top1 and mean centered gap per output (model, route, readout, stage, layer) and pair group
    (all 42 ordered rows, clean 8, Latin 6), over the language-pair rows."""
    keys = ["model", "route", "readout", "stage", "layer"]
    out = {name: df[in_group(df, pairs)].groupby(keys, dropna=False, sort=False)[["top1", "gap"]].mean()
           for name, pairs in GROUPS.items()}
    table = pd.concat(out, axis=1).swaplevel(axis=1)
    return table[[(col, name) for col in ("top1", "gap") for name in GROUPS]].round(3)


def draw_heatmap(rows: pd.DataFrame, model: str, route: str, stage: str, readout: str, out_dir,
                 layer: int | None = None) -> None:
    name = f"heatmap_embedding_{model}_{route}_{stage}" + (f"_L{layer}" if layer is not None else "") + ".png"
    detail = (f", read-out {readout}" if readout else "") + (f", layer {layer}" if layer is not None else "")
    plot_heatmap(rows, f"Embeddings of {model}, route {route}, stage {stage}{detail}: query language A against "
                 "candidate language B", out_dir / name)


def plot_lm_layers(lm: pd.DataFrame, best: int, out_path) -> None:
    """Mean top1 by layer over each pair group, read-out last: route pixels (left), text (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True, sharey=True)
    chance = 1 / lm.n.iloc[0]
    for ax, route, title in zip(axes, ("pixels", "text"), ("word image A → word image B", "typed A → typed B")):
        d = lm[(lm.route == route) & (lm.readout == "last")]
        for name, pairs in GROUPS.items():
            g = d[in_group(d, pairs)]
            mean = g.groupby("layer").top1.mean()
            per_layer = len(g) // max(len(mean), 1)
            ax.plot(mean.index, mean.values, color=GROUP_COLORS[name], lw=1.8, label=f"{name} ({per_layer} ordered pairs)")
        ax.axhline(chance, color="gray", ls="--", lw=1)
        ax.set_title(f"{title} (last read-out)", fontsize=11)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("layer (0 = input embeddings)")
    axes[0].axvline(best, color="gray", ls=":", lw=1)
    axes[0].text(best, 0.97, f" best layer {best}", color="gray", fontsize=9, va="top")
    axes[0].set_ylabel("rank-1 share, mean over ordered pairs")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
    fig.suptitle(f"{VLM_KEY} language model: same concept in two languages, by layer (dashed: chance {chance:.2f})",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def qwen_lm_figures(df: pd.DataFrame, out_dir) -> None:
    """ADR-XL04: heatmaps of the three routes, read-out last, at layer 36 and at the best layer; the layer
    figure; the group means at those layers."""
    lm = df[(df.model == VLM_KEY) & (df.stage == "LM")]
    best, last = best_layer(lm), int(lm.layer.max())
    for layer in sorted({best, last}):
        for route in LM_ROUTES:
            sub = lm[(lm.route == route) & (lm.readout == "last") & (lm.layer == layer)]
            draw_heatmap(sub, VLM_KEY, route, "LM", "last", out_dir, layer)
    plot_lm_layers(lm, best, out_dir / "qwen_lm_layers.png")
    print(f"{VLM_KEY} LM best layer (route pixels, read-out last, ADR-XL04): {best}")
    print(group_means(lm[(lm.readout == "last") & lm.layer.isin([best, last])]).to_string())


# A loader takes the manifest words and returns Units, or raises MissingInput. FIGURES: per source, figures
# that need all of its rows (outputs without layers get their heatmap in the main loop).
SOURCES = {"partI": load_part_i, "qwen_lm": load_qwen_lm, "qwen_stages": load_qwen_stages}
FIGURES = {"qwen_lm": qwen_lm_figures}


def merge_rows(path, new: pd.DataFrame, columns) -> pd.DataFrame:
    """The rows of new plus the rows already in path whose output (TAGS) new does not score, so a run that
    scores only some sources or stages (--sources, a skipped Qwen npz, a missing picture npz) does not
    delete the rows of the others. A rescored output keeps its place in the file; new outputs go last."""
    if not path.exists():
        return new.reset_index(drop=True)
    old = pd.read_csv(path, dtype={c: str for c in (*TAGS, "lang_a", "lang_b", "group") if c in columns})
    if list(old.columns) != list(columns):
        raise ValueError(f"{path} has columns {list(old.columns)}, expected {list(columns)}; move it away to rebuild")
    old[list(TAGS)] = old[list(TAGS)].fillna("")
    old["layer"] = old["layer"].astype("Int64")

    def keys(d: pd.DataFrame) -> list[tuple]:
        return list(zip(*(d[c] for c in TAGS)))

    scored = set(keys(new))
    kept = old[[k not in scored for k in keys(old)]]
    # an empty frame in concat turns every column to object (and 0.5 would be written as 0.5, not 0.50000000)
    merged = pd.concat([d for d in (kept, new) if len(d)] or [new], ignore_index=True)
    order: dict[tuple, int] = {}
    for k in keys(old) + keys(new):
        order.setdefault(k, len(order))
    rank = np.array([order[k] for k in keys(merged)])
    return merged.iloc[np.argsort(rank, kind="stable")].reset_index(drop=True)


def score(unit: Unit) -> list[dict]:
    rows = pair_rows(unit.E) if unit.E is not None else pair_rows_cross(unit.Q, unit.C)
    return [{**unit.tags(), **r} for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), help="default: every source")
    args = ap.parse_args()
    t0 = time.time()

    words = [c["word"] for c in json.loads(PHOTO_MANIFEST.read_text())["concepts"]]
    labels = {}
    for lang in LANGS:
        tr = load_translations(lang)
        missing = [w for w in words if not tr.get(w)]
        if missing:
            raise ValueError(f"no {lang} word in data/translations.tsv for: {', '.join(missing)}")
        labels[lang] = [tr[w] for w in words]

    units, used = [], []
    for name in args.sources or list(SOURCES):
        try:
            units += SOURCES[name](words)
            used.append(name)
        except MissingInput as e:
            if args.sources or name in REQUIRED:
                sys.exit(str(e))
            print(f"{name}: skipped, {e}", flush=True)

    rows, look = [], []
    out_dir = CORE_DIR / "crosslang"
    out_dir.mkdir(parents=True, exist_ok=True)
    for unit in units:
        t = time.time()
        unit_rows = score(unit)
        rows += unit_rows
        if unit.E is not None:
            look += [{**unit.tags(), **r} for r in lookalike_rows(unit.E, labels)]
        if unit_rows and all(r["layer"] is None for r in unit_rows):  # no layers: one heatmap per unit
            draw_heatmap(pd.DataFrame(unit_rows), unit.model, unit.route, unit.stage, unit.readout, out_dir)
        print(f"{unit.model} {unit.route} {unit.readout or '-'} {unit.stage}: {len(unit_rows)} rows, "
              f"{time.time() - t:.1f} s", flush=True)

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["layer"] = df["layer"].astype("Int64")  # 36, not 36.0; empty where there are no layers
    lk = pd.DataFrame(look, columns=LOOKALIKE_COLUMNS)
    lk["layer"] = lk["layer"].astype("Int64")
    scored = len(df)
    df = merge_rows(CORE_DIR / "crosslang_embeddings.csv", df, COLUMNS)
    lk = merge_rows(CORE_DIR / "crosslang_embeddings_lookalike.csv", lk, LOOKALIKE_COLUMNS)
    # 8 decimals: cos_same - cos_diff == gap holds to 1e-8 in the file
    df.to_csv(CORE_DIR / "crosslang_embeddings.csv", index=False, float_format="%.8f")
    lk.to_csv(CORE_DIR / "crosslang_embeddings_lookalike.csv", index=False, float_format="%.8f")
    for name in used:
        if name in FIGURES:
            FIGURES[name](df, out_dir)
    print(group_means(df[df.layer.isna()]).to_string())
    print(f"sources {', '.join(used)}: {scored} rows scored, {len(df) - scored} kept from other sources; "
          f"{len(lk)} look-alike rows -> {CORE_DIR} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
