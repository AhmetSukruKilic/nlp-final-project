"""Score pictures decoded from word-image embeddings: which concept does an independent classifier see?

Used by scripts/nn_decode.py. A word the model gets wrong at rank 1 has two candidate concepts: its true
concept and the model's rank-1 pick. The decoded picture is labelled by a classifier restricted to the
tested concepts, and the label is sorted into "true", "pick" or "neither".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.compare import bootstrap_ci

OUTCOMES = ("true", "pick", "neither")


def decode_jobs(examples: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per (lang, word) of `model` in nn_examples.csv, in first-seen order.

    Columns: lang, word, shown, rank1_concept, right (rank1_concept == word), views (sorted, ;-joined).
    A word in both the language view and the concept view is decoded once.
    """
    rows = examples[examples["model"] == model]
    if rows.empty:
        raise ValueError(f"no rows for model {model!r} in the examples table")
    views = rows.groupby(["lang", "word"], sort=False)["view"].agg(lambda v: ";".join(sorted(set(v))))
    first = rows.drop_duplicates(["lang", "word"])[["lang", "word", "shown", "rank1_concept"]]
    jobs = first.merge(views.rename("views").reset_index(), on=["lang", "word"], how="left")
    return jobs.assign(right=jobs["rank1_concept"] == jobs["word"]).reset_index(drop=True)


def restricted_labels(logits: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Position in `tested` (ImageNet indices) of the highest-scoring tested class, per image."""
    if logits.ndim != 2 or tested.ndim != 1:
        raise ValueError(f"need (N,C) logits and 1-D tested indices, got {logits.shape} and {tested.shape}")
    return np.argmax(logits[:, tested], axis=1)


def outcomes(label: np.ndarray, true: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """"true" if the classifier names the word's own concept, else "pick" if it names the model's rank-1
    pick, else "neither". For a right word (true == pick) a match counts as "true"."""
    return np.where(label == true, "true", np.where(label == pick, "pick", "neither"))


def chance_levels(pool: np.ndarray, true: np.ndarray, pick: np.ndarray, n_classes: int) -> dict[str, float]:
    """Expected shares if the classifier's label ignored the picture's content.

    chance_uniform: every one of n_classes equally likely (1 / n_classes for "true" and for "pick").
    chance_*_empirical: labels drawn from `pool`, the classifier's observed label frequencies over all
    decoded word images. This is the fairer baseline when the decoder favours a few hub classes.
    """
    freq = np.bincount(pool, minlength=n_classes) / len(pool)
    return {"chance_uniform": 1.0 / n_classes,
            "chance_true_empirical": float(freq[true].mean()),
            "chance_pick_empirical": float(freq[pick].mean())}


def outcome_summary(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Per language: n and the share of each outcome, each with a 95% bootstrap interval over words."""
    rows = []
    for lang, g in df.groupby("lang", sort=False):
        row: dict = {"lang": lang, "n": len(g)}
        for name in OUTCOMES:
            hit = (g["outcome"] == name).to_numpy(dtype=float)
            low, high = bootstrap_ci(hit, n_boot, seed)
            row |= {name: float(hit.mean()), f"{name}_ci_low": low, f"{name}_ci_high": high}
        rows.append(row)
    return pd.DataFrame(rows)


def label_diversity(labels: np.ndarray) -> float:
    """Distinct labels over number of images: near 1/N when every decode looks like the same thing."""
    return len(np.unique(labels)) / len(labels)
