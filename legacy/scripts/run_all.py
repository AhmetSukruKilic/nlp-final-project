"""Full pipeline: compute directions -> save npz -> evaluate -> visual control -> plots.

Idempotent: skips a model/lang whose npz already exists unless --force.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.backgrounds import load_backgrounds
from src.config import DATA_DIR, N_BACKGROUNDS, RESULTS_DIR, settings_for
from src.chinese_visual_control import run_visual_control
from src.embed import run_and_save
from src.evaluate import dump_neighbors, evaluate
from src.plots import plot_retrieval, plot_visual_control
from src.vocab import load_vocab

VOCAB_PATH = {"en": DATA_DIR / "vocab_en.json", "zh": DATA_DIR / "vocab_zh.json"}
UNIHAN_PATH = DATA_DIR / "unihan" / "Unihan_IRGSources.txt"


def add_untrained_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Paper criterion: a score is above baseline if it exceeds the untrained ViT-B by more than
    twice the standard error of the difference, sqrt(se^2 + se_untrained^2)."""
    df = df.drop(columns=[c for c in ("untrained_score", "untrained_se", "above_untrained") if c in df], errors="ignore")
    keys = ["lang", "variant", "task_type", "task"]
    base = df[df["model"] == "untrained_vitb"][keys + ["score", "se"]].rename(
        columns={"score": "untrained_score", "se": "untrained_se"}
    )
    if base.empty:
        return df
    out = df.merge(base, on=keys, how="left")
    se_diff = (out["se"] ** 2 + out["untrained_se"] ** 2) ** 0.5
    out["above_untrained"] = ((out["score"] - out["untrained_score"]) > 2 * se_diff).astype("boolean")
    out.loc[out["model"] == "untrained_vitb", "above_untrained"] = pd.NA
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dinov2_b", "clip_b16", "untrained_vitb"])
    parser.add_argument("--langs", nargs="+", default=["en", "zh"])
    parser.add_argument("--n-bg", type=int, default=N_BACKGROUNDS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--embed-only", action="store_true",
                        help="save embeddings and stop (evaluate later, e.g. on another machine)")
    args = parser.parse_args()

    emb_dir = RESULTS_DIR / "embeddings"
    metrics_dir = RESULTS_DIR / "metrics"
    figures_dir = RESULTS_DIR / "figures"
    emb_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    backgrounds = load_backgrounds(DATA_DIR / "backgrounds", n=args.n_bg)
    manifest = json.loads((DATA_DIR / "backgrounds" / "manifest.json").read_text())
    background_source = manifest["source"]

    all_metrics = []

    for lang in args.langs:
        vocab = load_vocab(VOCAB_PATH[lang])
        settings = settings_for(lang)

        paths = {m: emb_dir / f"{m}_{lang}.npz" for m in args.models}
        todo = [m for m in args.models if args.force or not paths[m].exists()]
        for m in args.models:
            if m not in todo:
                print(f"skip (exists): {paths[m]}")
        if todo:
            # one render pass shared by all models (identical images for every model)
            print(f"computing directions: models={todo} lang={lang} n_bg={args.n_bg}")
            info = run_and_save(todo, vocab, backgrounds, settings, paths, background_source)
            print(f"  done in {info['seconds']:.1f}s on {info['device']}", flush=True)
        if args.embed_only:
            continue

        for model_key in args.models:
            emb_path = paths[model_key]
            for variant in ("centered", "uncentered", "no_control"):
                df = evaluate(emb_path, vocab, variant)
                df.insert(0, "model", model_key)
                all_metrics.append(df)

            dump_neighbors(emb_path, vocab, metrics_dir / f"neighbors_{model_key}_{lang}.json")

        if lang in ("zh", "en"):
            for model_key in args.models:
                emb_path = emb_dir / f"{model_key}_{lang}.npz"
                unihan = UNIHAN_PATH if UNIHAN_PATH.exists() else None
                out_path = metrics_dir / f"visual_control_{model_key}_{lang}.json"
                result = run_visual_control(emb_path, vocab, out_path, unihan)
                plot_visual_control(result["rows"], figures_dir / f"visual_control_{model_key}_{lang}.png")

    if not all_metrics:
        print("embed-only: embeddings saved, evaluation skipped.")
        return
    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_path = metrics_dir / "metrics.csv"
    if metrics_path.exists():
        # keep rows from earlier runs (other langs/models); replace rows for what was just recomputed
        old = pd.read_csv(metrics_path)
        done = set(zip(metrics_df["model"], metrics_df["lang"]))
        old = old[[(m, l) not in done for m, l in zip(old["model"], old["lang"])]]
        metrics_df = pd.concat([old, metrics_df], ignore_index=True)
    metrics_df = add_untrained_comparison(metrics_df)
    metrics_df.to_csv(metrics_path, index=False)
    print(f"wrote {len(metrics_df)} metric rows to {metrics_path}")

    centered = metrics_df[metrics_df["variant"] == "centered"]
    for lang in args.langs:
        sub = centered[centered["lang"] == lang]
        if not sub.empty:
            plot_retrieval(sub, figures_dir / f"retrieval_{lang}.png")

    print("done.")


if __name__ == "__main__":
    main()
