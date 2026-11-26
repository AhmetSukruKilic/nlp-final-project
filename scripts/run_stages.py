"""Stage diagnostic on the base model and the training gate (Q15, ADR-QL13, ADR-QL14).

    python -m scripts.run_stages --smoke   # first 3 concepts: checks keys and shapes, writes nothing
    python -m scripts.run_stages           # 50 concepts, 7 languages; seconds, no model, no GPU

Reads crosslang-cosine C11's npz (results/<user>/embeddings/qwen_states_qwen25_vl_3b.npz; check its sha256
against qwen_states_meta.json, or regenerate it with scripts.run_qwen_states) and Q02's per-reply table
(vlm_behaviour.csv) for S4. Writes results/<user>/core/vlm_stages.csv, vlm_gate.csv and vlm_stages.png.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.run_vlm import COLORS
from src.config import CORE_DIR, EMBEDDINGS_DIR, LANG_NAMES
from src.vlm import VLM_KEY
from src.vlm_stages import gate_verdict, reply_row, stage_rows

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
TRAINED = ("es", "ru", "ar")
NPZ = EMBEDDINGS_DIR / f"qwen_states_{VLM_KEY}.npz"
COLUMNS = ["stage", "layer", "pair", "lang", "n", "top1", "ci_low", "ci_high", "median_rank", "gap", "p",
           "cos_match", "cos_other", "cos_match_raw", "cos_other_raw"]
S3_TICKS = (0, 12, 24, 36)


def rows_for(z, n: int | None, beh: pd.DataFrame | None, n_perm: int | None = None) -> pd.DataFrame:
    kw = {} if n_perm is None else {"n_perm": n_perm}
    cut = (lambda a: a) if n is None else (lambda a: a[:n])
    out = []
    for lang in LANGS:
        pairs = [("pixels_photo", "photo")] + ([] if lang == "en" else [(f"pixels_{lang}_pixels_en", "pixels_en")])
        for pair, other in pairs:
            for stage in ("S0", "S1", "S2"):
                for r in stage_rows(cut(z[f"{stage}__pixels_{lang}"]), cut(z[f"{stage}__{other}"]), **kw):
                    out.append({**r, "stage": stage, "layer": np.nan, "pair": pair, "lang": lang})
            for r in stage_rows(cut(z[f"last__pixels_{lang}"]), cut(z[f"last__{other}"]), **kw):
                out.append({**r, "stage": "S3", "pair": pair, "lang": lang})
        if beh is not None:
            b = beh[(beh.lang == lang) & (beh.route == "pixels") & (beh.ask == "english")]
            out.append({**reply_row(b.correct_en.to_numpy()), "stage": "S4", "layer": np.nan,
                        "pair": "pixels_photo", "lang": lang})
    return pd.DataFrame(out).reindex(columns=COLUMNS)


def best_s3(df: pd.DataFrame, lang: str) -> pd.Series:
    s3 = df[(df.stage == "S3") & (df.pair == "pixels_photo") & (df.lang == lang)]
    return s3.loc[s3.top1.idxmax()]


def stage_map(df: pd.DataFrame, lang: str) -> dict:
    m = {s: df[(df.stage == s) & (df.pair == "pixels_photo") & (df.lang == lang)].iloc[0].to_dict()
         for s in ("S0", "S1", "S2", "S4")}
    m["S3"] = best_s3(df, lang).to_dict()
    return m


def gate(df: pd.DataFrame) -> pd.DataFrame:
    en = stage_map(df, "en")
    rows = []
    for lang in TRAINED:
        m = stage_map(df, lang)
        rows.append({"lang": lang, "verdict": gate_verdict(m, en), "s1_top1": m["S1"]["top1"],
                     "s2_top1": m["S2"]["top1"], "s3_best_top1": m["S3"]["top1"],
                     "s3_best_layer": int(m["S3"]["layer"]), "s4_english": m["S4"]["top1"],
                     "en_s3_best_top1": en["S3"]["top1"]})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, path) -> None:
    labels = ["S0", "S1", "S2"] + [f"S3 L{l}" for l in S3_TICKS] + ["S3 best", "S4"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (title, pair_of) in zip(axes, (("Meaning: word image vs photos", lambda l: "pixels_photo"),
                                           ("Agreement: word image vs English word image",
                                            lambda l: f"pixels_{l}_pixels_en"))):
        for lang in LANGS:
            pair = pair_of(lang)
            d = df[(df.lang == lang) & (df.pair == pair)]
            if d.empty:
                continue
            ys = [d[d.stage == s].top1.iloc[0] for s in ("S0", "S1", "S2")]
            s3 = d[d.stage == "S3"].set_index("layer").top1
            ys += [s3.loc[l] for l in S3_TICKS] + [s3.max()]
            s4 = d[d.stage == "S4"].top1
            ys += [s4.iloc[0] if len(s4) else np.nan]
            ax.plot(range(len(labels)), ys, marker="o", color=COLORS[lang], label=LANG_NAMES[lang])
        ax.axhline(0.02, color="grey", lw=0.8, ls=":")
        ax.set_xticks(range(len(labels)), labels, rotation=30)
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("rank-1 share among 50 concepts")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Qwen2.5-VL-3B base: where each language's word image meets its meaning (dotted = chance)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    z = np.load(NPZ)
    print(f"{NPZ.name}: {len(z.files)} arrays, e.g. S1__pixels_en {z['S1__pixels_en'].shape}, "
          f"last__photo {z['last__photo'].shape}")
    beh = pd.read_csv(CORE_DIR / "vlm_behaviour.csv")
    if args.smoke:
        df = rows_for(z, 3, beh, n_perm=20)
        print(df.groupby(["stage", "pair"]).size().to_string())
        print("smoke test passed; nothing written")
        return
    df = rows_for(z, None, beh)
    df.to_csv(CORE_DIR / "vlm_stages.csv", index=False)  # full precision: Verification checks gap to 1e-6
    g = gate(df)
    g.to_csv(CORE_DIR / "vlm_gate.csv", index=False, float_format="%.4f")
    plot(df, CORE_DIR / "vlm_stages.png")
    print(df[df.stage.isin(["S0", "S1", "S2"]) & (df.pair == "pixels_photo")]
          .pivot(index="lang", columns="stage", values="top1").to_string())
    print(g.to_string(index=False))
    print(f"wrote {len(df)} rows -> {CORE_DIR / 'vlm_stages.csv'}, vlm_gate.csv, vlm_stages.png")


if __name__ == "__main__":
    main()
