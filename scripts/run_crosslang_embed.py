"""Cross-language agreement of embeddings (SPEC section X, family 1): for one concept, are the embeddings of
its 7 language versions close to each other? Reads saved arrays only, runs no model.

    python -m scripts.run_crosslang_embed                     # every source whose input exists
    python -m scripts.run_crosslang_embed --sources partI     # only these sources

Sources (SOURCES): partI = DINOv3-H, CLIP-B/16 and untrained ViT-B word images, from
results/<user>/embeddings/core_<model>.npz (python -m scripts.run_core). partI is required: a missing npz
stops the run. Other sources are skipped when their input is missing, unless named in --sources.

Writes results/<user>/core/: crosslang_embeddings.csv, crosslang_embeddings_lookalike.csv (rewritten from
the sources run), crosslang/heatmap_embedding_<model>_<route>_<stage>.png. All of it is committed; only
the npz it reads (results/<user>/embeddings/) is gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST
from src.crosslang import (CLEAN_PAIRS, COLUMNS, LANGS, LOOKALIKE_PAIRS, lookalike_rows, pair_rows, pair_rows_cross,
                           plot_heatmap)

PART_I_MODELS = ("dinov3_h", "clip_b16", "untrained_vitb")
TAGS = ("output", "model", "route", "readout", "stage")
LOOKALIKE_COLUMNS = (*TAGS, "layer", "lang_a", "lang_b", "group", "n", "top1_ab", "top1_ba", "cos_same")
REQUIRED = ("partI",)
# Pair groups for the printed summary (ADR-XL10); each pair stands for both directions.
GROUPS = {"all": None, "clean": CLEAN_PAIRS, "Latin": LOOKALIKE_PAIRS[:3]}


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


# A loader takes the manifest words and returns Units, or raises MissingInput.
SOURCES = {"partI": load_part_i}


def score(unit: Unit) -> list[dict]:
    rows = pair_rows(unit.E) if unit.E is not None else pair_rows_cross(unit.Q, unit.C)
    return [{**unit.tags(), **r} for r in rows]


def group_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean top1 and mean centered gap per output (model, route, readout, stage, layer) and pair group
    (all 42 ordered rows, clean 8, Latin 6), over the language-pair rows."""
    df = df[df.lang_b.isin(LANGS)]
    pair = df.apply(lambda r: frozenset((r.lang_a, r.lang_b)), axis=1)
    keys = ["model", "route", "readout", "stage", "layer"]
    out = {}
    for name, pairs in GROUPS.items():
        sub = df if pairs is None else df[pair.isin([frozenset(p) for p in pairs])]
        out[name] = sub.groupby(keys, dropna=False, sort=False)[["top1", "gap"]].mean()
    table = pd.concat(out, axis=1).swaplevel(axis=1)
    return table[[(col, name) for col in ("top1", "gap") for name in GROUPS]].round(3)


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
            name = f"heatmap_embedding_{unit.model}_{unit.route}_{unit.stage}.png"
            readout = f", read-out {unit.readout}" if unit.readout else ""
            plot_heatmap(pd.DataFrame(unit_rows), f"Embeddings of {unit.model}, route {unit.route}, stage "
                         f"{unit.stage}{readout}: query language A against candidate language B", out_dir / name)
        print(f"{unit.model} {unit.route} {unit.readout or '-'} {unit.stage}: {len(unit_rows)} rows, "
              f"{time.time() - t:.1f} s", flush=True)

    # 8 decimals: cos_same - cos_diff == gap holds to 1e-8 in the file
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(CORE_DIR / "crosslang_embeddings.csv", index=False, float_format="%.8f")
    pd.DataFrame(look, columns=LOOKALIKE_COLUMNS).to_csv(CORE_DIR / "crosslang_embeddings_lookalike.csv",
                                                         index=False, float_format="%.8f")
    print(group_means(df).to_string())
    print(f"sources {', '.join(used)}: {len(df)} rows, {len(look)} look-alike rows -> {CORE_DIR} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
