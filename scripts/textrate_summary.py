"""T05: summarise the 15 text-rate runs, decide the pre-registered gate (ADR-TR11) and plot the trend.

Reads results/<user>/textrate/runs/*.csv and *.json (never rewrites them) and writes, next to runs/:
  textrate_metrics.csv  rank-1 per run and per rate (mean over seeds), with class-bootstrap 95% intervals
  textrate_gate.csv     ADR-TR11 conditions (a) per seed and (b) pooled, and the final verdict
  textrate_trend.png    rank-1 against text rate, English / Russian / scrambled English, seen and unseen fonts

Intervals are over the 10 classes (ADR-TR09): each class pools its word images (12 per run, 36 over three
seeds) into one hit share, and src.compare.bootstrap_ci resamples those 10 shares.

    .venv/bin/python -m scripts.textrate_summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.compare import bootstrap_ci  # noqa: E402
from src.concepts import load_translations  # noqa: E402
from src.config import N_BOOT, SEED, TEXTRATE_DIR  # noqa: E402
from src.spelling import spelling_similarity  # noqa: E402
from src.textrate import CLASSES, SCRAMBLED, TEST_LANGS, translit_ru  # noqa: E402

COGNATE = 0.5  # = scripts.run_core.COGNATE (ADR-TR07); copied so this script does not import torch
RATES = (0, 5, 20, 50)
SEEDS = (0, 1, 2)
EPOCHS = 60
ROWS_PER_RUN = 120 * len(TEST_LANGS)
MIN_PHOTO_ACC = 0.60  # T05 non-negotiable: a 0% run below this stops the summary (ADR-TR13)
LANG_NAMES = {"en": "English", "ru": "Russian", "en_scr": "scrambled English"}


def expected_run_ids() -> list[str]:
    ids = [f"resnet18-untrained-s{s}" for s in SEEDS]
    return ids + [f"resnet18-sup-r{r:02d}-s{s}" for r in RATES for s in SEEDS]


def word_to_class() -> dict[tuple[str, str], str]:
    """(lang, drawn word) -> English class name."""
    ru = load_translations("ru")
    out = {}
    for c in CLASSES:
        out[("en", c)] = c
        out[("en_scr", SCRAMBLED[c])] = c
        out[("ru", ru[c])] = c
    return out


def ru_lookalikes() -> set[str]:
    """Classes whose Russian word, transliterated, spells like the English name (ADR-TR07)."""
    ru = load_translations("ru")
    return {c for c in CLASSES if spelling_similarity(translit_ru(ru[c]), c) >= COGNATE}


def load_runs(runs_dir: Path, expected: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All word-image rows (with a `cls` column) and one row per run json. Raises on anything incomplete."""
    expected = expected_run_ids() if expected is None else expected
    missing = [r for r in expected if not (runs_dir / f"{r}.json").exists() or not (runs_dir / f"{r}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"runs missing in {runs_dir}: {', '.join(missing)}")
    w2c = word_to_class()
    frames, metas = [], []
    for rid in expected:
        meta = json.loads((runs_dir / f"{rid}.json").read_text())
        df = pd.read_csv(runs_dir / f"{rid}.csv")
        if len(df) != ROWS_PER_RUN:
            raise ValueError(f"{rid}: {len(df)} rows, expected {ROWS_PER_RUN}")
        want_epochs = 0 if meta["train"] == "untrained" else EPOCHS
        if meta["epochs"] != want_epochs or set(df["epochs"]) != {want_epochs}:
            raise ValueError(f"{rid}: epochs {meta['epochs']}, expected {want_epochs}")
        if sorted(df["lang"].value_counts().items()) != sorted((lang, 120) for lang in TEST_LANGS):
            raise ValueError(f"{rid}: expected 120 rows for each of {TEST_LANGS}")
        df["cls"] = [w2c[(lang, word)] for lang, word in zip(df["lang"], df["word"])]
        df["run_id"] = rid
        frames.append(df)
        metas.append(meta)
    runs, meta = pd.concat(frames, ignore_index=True), pd.DataFrame(metas)
    low = meta[(meta["train"] == "sup") & (meta["rate"] == 0) & (meta["photo_acc"] < MIN_PHOTO_ACC)]
    if len(low):
        raise ValueError(f"0% run photo_acc below {MIN_PHOTO_ACC} (ADR-TR13, stop): {', '.join(low['run_id'])}")
    return runs, meta


def class_shares(df: pd.DataFrame, col: str = "hit") -> pd.Series:
    """Hit share per class (pooling every word image of that class in df), indexed by class."""
    return df.groupby("cls")[col].mean()


def share_with_ci(df: pd.DataFrame, col: str = "hit") -> tuple[float, float, float, int]:
    """Mean over classes of the per-class share, its class-bootstrap 95% interval, and the class count."""
    shares = class_shares(df, col).to_numpy(dtype=float)
    low, high = bootstrap_ci(shares, N_BOOT, SEED)
    return float(shares.mean()), low, high, len(shares)


def gate(runs: pd.DataFrame) -> pd.DataFrame:
    """ADR-TR11 on English, all four fonts: (a) r50 > r00 for each seed; (b) the class-bootstrap interval of
    the per-class r50 - r00 difference, pooled over seeds, excludes 0."""
    en = runs[(runs["lang"] == "en") & (runs["train"] == "sup")]
    rows = []
    for s in SEEDS:
        hi = en[(en["rate"] == 50) & (en["seed"] == s)]["hit"].mean()
        lo = en[(en["rate"] == 0) & (en["seed"] == s)]["hit"].mean()
        rows.append({"condition": f"a_seed{s}_r50_minus_r00", "value": hi - lo, "ci_low": np.nan,
                     "ci_high": np.nan, "pass": bool(hi > lo)})
    diff = class_shares(en[en["rate"] == 50]) - class_shares(en[en["rate"] == 0])
    low, high = bootstrap_ci(diff.to_numpy(dtype=float), N_BOOT, SEED)
    rows.append({"condition": "b_pooled_r50_minus_r00", "value": float(diff.mean()), "ci_low": low,
                 "ci_high": high, "pass": bool(low > 0 or high < 0)})
    rows.append({"condition": "gate", "value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                 "pass": all(r["pass"] for r in rows)})
    return pd.DataFrame(rows)


def metrics(runs: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per (level, train, rate, seed, lang, fonts, words). level 'run' = one seed, 'rate' = the
    three seeds pooled per class. words = all, or for Russian also lookalike / other (ADR-TR07)."""
    look = ru_lookalikes()
    photo = meta.set_index("run_id")["photo_acc"]
    font_sets = {"all": None, "seen": True, "unseen": False}
    groups = []
    for (train, rate), g in runs.groupby(["train", "rate"], dropna=False):
        rate_v = "" if train == "untrained" else int(rate)
        groups.append(("rate", train, rate_v, "all", g))
        for seed, gs in g.groupby("seed"):
            groups.append(("run", train, rate_v, int(seed), gs))
    rows = []
    for level, train, rate, seed, g in groups:
        for lang in TEST_LANGS:
            gl = g[g["lang"] == lang]
            word_sets = {"all": gl}
            if lang == "ru":
                word_sets["lookalike"] = gl[gl["cls"].isin(look)]
                word_sets["other"] = gl[~gl["cls"].isin(look)]
            for fonts, seen in font_sets.items():
                for words, gw in word_sets.items():
                    gf = gw if seen is None else gw[gw["font_seen"] == seen]
                    r1, low, high, n_cls = share_with_ci(gf)
                    head = pd.to_numeric(gf["head_hit"], errors="coerce")
                    rows.append({"level": level, "train": train, "rate": rate, "seed": seed, "lang": lang,
                                 "fonts": fonts, "words": words, "n_classes": n_cls, "n_images": len(gf),
                                 "rank1": r1, "ci_low": low, "ci_high": high,
                                 "head_acc": head.mean() if head.notna().any() else np.nan,
                                 "photo_acc": photo[gf["run_id"].unique()].mean()})
    out = pd.DataFrame(rows)
    order = {"untrained": 0, "sup": 1}
    out["_t"] = out["train"].map(order)
    out["_r"] = pd.to_numeric(out["rate"], errors="coerce").fillna(-1)
    out["_s"] = pd.to_numeric(out["seed"], errors="coerce").fillna(-1)
    out = out.sort_values(["_t", "_r", "level", "_s"], kind="stable").drop(columns=["_t", "_r", "_s"])
    return out.reset_index(drop=True)


def plot(m: pd.DataFrame, out_path: Path) -> None:
    """Rank-1 against text rate, one panel per font set, one line per language, untrained and chance lines."""
    colors = {"en": "#1f77b4", "ru": "#d62728", "en_scr": "#7f7f7f"}
    pooled = m[(m["level"] == "rate") & (m["words"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, fonts, title in zip(axes, ("seen", "unseen"), ("Fonts seen in training (Noto Sans)",
                                                           "Unseen fonts (Noto Serif, Caveat)")):
        sup = pooled[(pooled["train"] == "sup") & (pooled["fonts"] == fonts)]
        unt = pooled[(pooled["train"] == "untrained") & (pooled["fonts"] == fonts)]
        for lang in TEST_LANGS:
            d = sup[sup["lang"] == lang].sort_values("rate", key=lambda s: s.astype(int))
            x = d["rate"].astype(int).to_numpy()
            ax.plot(x, d["rank1"], "o-", color=colors[lang], label=LANG_NAMES[lang])
            ax.fill_between(x, d["ci_low"], d["ci_high"], color=colors[lang], alpha=0.15, linewidth=0)
            u = unt[unt["lang"] == lang]["rank1"]
            if len(u):
                ax.axhline(float(u.iloc[0]), color=colors[lang], linestyle=":", linewidth=1)
        ax.axhline(1 / len(CLASSES), color="black", linestyle="--", linewidth=1, label="chance (10%)")
        ax.set_xticks(RATES)
        ax.set_xlabel("training photos with a pasted English word (%)")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("rank-1 on 10-class word images")
    axes[0].plot([], [], ":", color="black", linewidth=1, label="untrained (dotted, per language)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("ResNet-18 trained from scratch: word-image rank-1 vs text rate (mean of 3 seeds, "
                 "95% class-bootstrap band)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=TEXTRATE_DIR, help="folder holding runs/")
    args = ap.parse_args(argv)
    runs, meta = load_runs(args.dir / "runs")
    g = gate(runs)  # decided first, before any other number (T05 non-negotiable)
    g.to_csv(args.dir / "textrate_gate.csv", index=False, float_format="%.4f")
    m = metrics(runs, meta)
    m.to_csv(args.dir / "textrate_metrics.csv", index=False, float_format="%.4f")
    plot(m, args.dir / "textrate_trend.png")
    print(f"{len(meta)} runs; gate {'PASS' if g.iloc[-1]['pass'] else 'FAIL'}; Russian look-alikes: "
          f"{', '.join(sorted(ru_lookalikes()))}")
    print("wrote", *(args.dir / f for f in ("textrate_gate.csv", "textrate_metrics.csv", "textrate_trend.png")))


if __name__ == "__main__":
    main()
