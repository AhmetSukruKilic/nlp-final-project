"""Q12: ft_compare.csv and ft_compare.png, base vs lm vs vision (3 seeds each), from saved states.

    python -m scripts.ft_compare                 # needs base + the 6 tags (lm_seed{0,1,2}, vision_seed{0,1,2})
    python -m scripts.ft_compare --allow-missing # whatever tags exist (base only is a dry run; nothing written
                                                 # unless every tag is there, or --out-suffix is given)

Inputs per model (tag None = base): results/<user>/embeddings/vlm_qwen25_vl_3b[_TAG].npz,
vlm_conflict_qwen25_vl_3b[_TAG].npz, results/<user>/core/vlm_behaviour[_TAG].csv. The best layer for
pixels_photo_best comes from the base vlm_layers.csv only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST
from src.ft_compare import METRICS, base_best_layer, model_hits, table
from src.outputs import tagged
from src.vlm import VLM_KEY

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
TAGS = {t: [f"{t}_seed{s}" for s in range(3)] for t in ("lm", "vision")}
HEADLINE = ("pixels_photo_best", "english_from_pixels")
COLORS = {"base": "#8a8f98", "lm": "#2f6fdf", "vision": "#d9822b"}


def inputs_exist(tag: str | None) -> bool:
    return all(p.exists() for p in (EMBEDDINGS_DIR / tagged(f"vlm_{VLM_KEY}.npz", tag),
                                     EMBEDDINGS_DIR / tagged(f"vlm_conflict_{VLM_KEY}.npz", tag),
                                     CORE_DIR / tagged("vlm_behaviour.csv", tag)))


def load_model(tag, words, counts, best):
    with np.load(EMBEDDINGS_DIR / tagged(f"vlm_{VLM_KEY}.npz", tag)) as z:
        if list(z["words"]) != words:
            raise ValueError(f"{tag or 'base'}: states hold other concepts")
        H = {k: z[k] for k in z.files if k.startswith("last__")}
    with np.load(EMBEDDINGS_DIR / tagged(f"vlm_conflict_{VLM_KEY}.npz", tag)) as z:
        Hc = {k: z[k] for k in z.files if k.startswith("last__")} | {"written": z["written"]}
    beh = pd.read_csv(CORE_DIR / tagged("vlm_behaviour.csv", tag))
    return model_hits(H, Hc, beh, words, counts, LANGS, best)


def plot(d: pd.DataFrame, out_path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(HEADLINE), figsize=(12, 4.2), sharey=True)
    for ax, metric in zip(axes, HEADLINE):
        m = d[d.metric == metric]
        models = [x for x in ("base", "lm", "vision") if x in set(m.model)]
        w = 0.8 / len(models)
        for i, model in enumerate(models):
            r = m[m.model == model].set_index("lang").reindex(LANGS)
            x = np.arange(len(LANGS)) + (i - (len(models) - 1) / 2) * w
            ax.bar(x, r.value, w, color=COLORS[model], label=model)
            ax.errorbar(x, r.value, yerr=[r.value - r.ci_low, r.ci_high - r.value], fmt="none", ecolor="black",
                        lw=0.8, capsize=2)
        ax.set_xticks(np.arange(len(LANGS)), LANGS)
        ax.set_title(metric.replace("_", " "))
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("share of the 50 test concepts")
    axes[0].legend(frameon=False)
    fig.suptitle("Base vs fine-tuned (mean over seeds, 95% concept-bootstrap interval)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--allow-missing", action="store_true", help="use the tags that exist")
    p.add_argument("--out-suffix", help="write ft_compare_<suffix>.csv/png even with missing tags")
    a = p.parse_args()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    words = [c["word"] for c in manifest["concepts"]]
    counts = np.array([len(manifest["photos"][w]) for w in words])
    base_layers = pd.read_csv(CORE_DIR / "vlm_layers.csv")
    best = {lang: base_best_layer(base_layers, lang) for lang in LANGS}

    present = {t: [x for x in tags if inputs_exist(x)] for t, tags in TAGS.items()}
    missing = [x for t, tags in TAGS.items() for x in tags if x not in present[t]]
    if missing and not a.allow_missing:
        raise SystemExit(f"missing tagged outputs for {missing} (run Q12's eval jobs, or pass --allow-missing)")

    base = load_model(None, words, counts, best)
    tuned = {t: [load_model(x, words, counts, best) for x in tags] for t, tags in present.items()}
    d = table(base, tuned)

    # The base rows must equal the committed base tables (same states, same scorer).
    lay = base_layers[(base_layers.readout == "last") & (base_layers.pair == "pixels_photo")]
    for lang in LANGS:
        for metric in ("pixels_photo_best", "pixels_photo_last"):
            r = d[(d.metric == metric) & (d.lang == lang) & (d.model == "base")].iloc[0]
            ref = lay[(lay.lang == lang) & (lay.layer == r.layer)].top1.item()
            if abs(r.value - ref) > 1e-9:
                raise RuntimeError(f"base {metric} {lang}: {r.value} != vlm_layers.csv {ref}")

    print(f"base best layers: {best}; tags used: {present}")
    with pd.option_context("display.width", 200):
        print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if missing and not a.out_suffix:
        print(f"\n{len(missing)} tags missing: nothing written (dry run)")
        return
    name = "ft_compare" if not a.out_suffix else f"ft_compare_{a.out_suffix}"
    d.to_csv(CORE_DIR / f"{name}.csv", index=False, float_format="%.4f")
    plot(d, CORE_DIR / f"{name}.png")
    print(f"wrote {CORE_DIR / name}.csv and .png ({len(d)} rows; metrics {list(METRICS)})")


if __name__ == "__main__":
    main()
