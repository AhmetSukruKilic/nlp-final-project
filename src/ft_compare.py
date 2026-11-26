"""Q12: base vs fine-tuned, per language and metric, with concept-bootstrap intervals pooled over seeds.

Metrics (fixed in Q12 before any fine-tuned number was seen):
  pixels_photo_best    rank-1, word image -> photo means, last token, at the BASE model's best layer
  pixels_photo_last    same at the last layer (36)
  english_from_pixels  V+3 correct_en, route pixels, ask english
  read_from_pixels     V+3 correct, route pixels, ask read
  photo_english        V+3 correct_en, route photo (language-free forgetting check)
  conflict_written     V+1 share_written, condition word, last layer (en, zh only)

Every metric is a mean of per-concept hits over the 50 test concepts. For a fine-tuned target the three
seeds' hits are averaged per concept first, then concepts are resampled (src.compare.bootstrap_ci).
Differences vs base are paired over concepts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compare import bootstrap_ci, correct_ranks, similarity
from src.config import N_BOOT, SEED
from src.conflict import leave_one_out

METRICS = ("pixels_photo_best", "pixels_photo_last", "english_from_pixels", "read_from_pixels",
           "photo_english", "conflict_written")
CONFLICT_LANGS = ("en", "zh")
COLUMNS = ["metric", "lang", "model", "layer", "n", "n_seeds", "value", "ci_low", "ci_high", "seed_sd",
           "diff", "diff_low", "diff_high"]


def per_concept_hits(Q: np.ndarray, C: np.ndarray, layer: int) -> np.ndarray:
    """Q, C (n, layers, D), row i = concept i. Rank-1 hit per concept at one layer, centered as in Part V
    (the same scoring as `src.vlm.layer_rows`, whose `top1` is the mean of this vector)."""
    return correct_ranks(similarity(Q[:, layer], C[:, layer])) == 1


def base_best_layer(base_layers: pd.DataFrame, lang: str) -> int:
    """Best `pixels_photo` last-token layer of the BASE model for `lang` (ties -> lowest layer). Chosen on
    base only and then held fixed for every adapter."""
    d = base_layers[(base_layers.readout == "last") & (base_layers.pair == "pixels_photo")
                    & (base_layers.lang == lang)].dropna(subset=["top1"]).sort_values("layer")
    if d.empty:
        raise ValueError(f"no base pixels_photo rows for {lang}")
    return int(d.loc[d.top1.idxmax(), "layer"])


def _stack(hits) -> np.ndarray:
    h = np.asarray(hits, dtype=float)
    return h[None] if h.ndim == 1 else h


def pooled_ci(hits, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """hits (n,) or (seeds, n). Mean over seeds per concept, then a concept bootstrap; seed SD of the
    per-seed shares (NaN for a single seed)."""
    h = _stack(hits)
    per_concept = h.mean(axis=0)
    low, high = bootstrap_ci(per_concept, n_boot, seed)
    sd = float(h.mean(axis=1).std(ddof=1)) if len(h) > 1 else float("nan")
    return {"value": float(per_concept.mean()), "ci_low": low, "ci_high": high, "seed_sd": sd,
            "n": h.shape[1], "n_seeds": len(h)}


def paired_diff_ci(hits, base_hits, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Fine-tuned minus base, paired over concepts: per-concept difference (seed mean minus base), then a
    concept bootstrap of its mean."""
    a, b = _stack(hits).mean(axis=0), np.asarray(base_hits, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"need the same concepts, got {a.shape} and {b.shape}")
    d = a - b
    low, high = bootstrap_ci(d, n_boot, seed)
    return {"diff": float(d.mean()), "diff_low": low, "diff_high": high}


def behaviour_hits(beh: pd.DataFrame, words: list[str], lang: str | None, route: str, ask: str | None,
                   column: str) -> np.ndarray:
    """Per-concept V+3 hits in `words` order from a vlm_behaviour table."""
    d = beh[beh.route == route]
    if ask is not None:
        d = d[d.ask == ask]
    if lang is not None:
        d = d[d.lang == lang]
    s = d.set_index("word")[column].astype(bool)
    if s.index.duplicated().any() or set(s.index) != set(words):
        raise ValueError(f"{route}/{ask}/{lang}: expected one row per concept")
    return s.loc[words].to_numpy()


def conflict_hits(Hc: dict, photo_means: np.ndarray, counts: np.ndarray, written: np.ndarray, lang: str,
                  layer: int) -> np.ndarray:
    """V+1 'written' hit per concept, last token: the photo with concept written[i]'s word on it ranks
    that concept first among leave-one-out photo means (as `src.conflict.conflict_rows`)."""
    C = leave_one_out(photo_means, Hc["last__none"], counts)
    return per_concept_hits(Hc[f"last__word_{lang}"], C[written], layer)


def model_hits(H: dict, Hc: dict, beh: pd.DataFrame, words: list[str], counts: np.ndarray, langs,
               best: dict[str, int]) -> dict[tuple[str, str], tuple[np.ndarray, int | None]]:
    """{(metric, lang): (hits (n,), layer)} for one model (base or one adapter)."""
    last = H["last__photo"].shape[1] - 1
    out = {}
    for lang in langs:
        Q, C = H[f"last__pixels_{lang}"], H["last__photo"]
        out[("pixels_photo_best", lang)] = (per_concept_hits(Q, C, best[lang]), best[lang])
        out[("pixels_photo_last", lang)] = (per_concept_hits(Q, C, last), last)
        out[("english_from_pixels", lang)] = (behaviour_hits(beh, words, lang, "pixels", "english", "correct_en"), None)
        out[("read_from_pixels", lang)] = (behaviour_hits(beh, words, lang, "pixels", "read", "correct"), None)
    out[("photo_english", "all")] = (behaviour_hits(beh, words, None, "photo", None, "correct_en"), None)
    for lang in CONFLICT_LANGS:
        if Hc is not None:
            out[("conflict_written", lang)] = (conflict_hits(Hc, H["last__photo"], counts, Hc["written"], lang, last), last)
    return out


def table(base: dict, tuned: dict[str, list[dict]], n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """base: model_hits of the base model. tuned: {"lm": [model_hits per seed], "vision": [...]}."""
    rows = []
    for (metric, lang), (b, layer) in base.items():
        rows.append({"metric": metric, "lang": lang, "model": "base", "layer": layer, **pooled_ci(b, n_boot, seed),
                     "diff": float("nan"), "diff_low": float("nan"), "diff_high": float("nan")})
        for model, seeds in tuned.items():
            if not seeds:
                continue
            h = np.stack([s[(metric, lang)][0] for s in seeds])
            rows.append({"metric": metric, "lang": lang, "model": model, "layer": layer,
                         **pooled_ci(h, n_boot, seed), **paired_diff_ci(h, b, n_boot, seed)})
    d = pd.DataFrame(rows, columns=COLUMNS)
    d["metric"] = pd.Categorical(d.metric, METRICS, ordered=True)
    return d.sort_values(["metric", "lang", "model"], key=lambda s: s if s.name != "model" else
                         s.map({"base": 0, "lm": 1, "vision": 2}), ignore_index=True)
