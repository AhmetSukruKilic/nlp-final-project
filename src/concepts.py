"""The concepts under test: a seeded random sample of the paper's 200 ImageNet class names."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES_PATH, N_CONCEPTS, SAMPLE_SEED, TRANSLATIONS_PATH


def load_class_names(path: Path = CLASS_NAMES_PATH) -> list[dict]:
    """All 200 rows: word, wnid, imagenet_index (int), category, class_name. Sorted by word."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [dict(r, imagenet_index=int(r["imagenet_index"])) for r in csv.DictReader(f, delimiter="\t")]
    return sorted(rows, key=lambda r: r["word"])


def sample_concepts(n: int = N_CONCEPTS, seed: int = SAMPLE_SEED, path: Path = CLASS_NAMES_PATH) -> list[dict]:
    """n names drawn uniformly without replacement, returned sorted by word. Same (n, seed) = same sample."""
    rows = load_class_names(path)
    if not 2 <= n <= len(rows):
        raise ValueError(f"n must be between 2 and {len(rows)}, got {n}")
    idx = np.sort(np.random.default_rng(seed).choice(len(rows), size=n, replace=False))
    return [rows[i] for i in idx]


def load_translations(lang: str, path: Path = TRANSLATIONS_PATH) -> dict[str, str]:
    """English name -> the word in `lang`. For "en" the name itself."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if lang != "en" and lang not in rows[0]:
        raise ValueError(f"no column {lang!r} in {path.name}")
    return {r["word"]: r["word"] if lang == "en" else r[lang] for r in rows}
