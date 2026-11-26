"""Leakage-proof class split for the LoRA fine-tune (SPEC Part F, ADR-QL05).

Training pool: ImageNet-1k classes whose index is not one of the 200 paper names, minus every class that
shares a word with any synonym of the 50 sampled test concepts. Words are the lower-cased comma-separated
synonyms split on spaces and hyphens; words shorter than MIN_WORD_LEN are ignored on both sides, so "a" or
"of" never cause a drop. From the pool, N_DEV classes are held out as `dev` with a fixed seed; the rest
are `train`. Pure functions; scripts/build_ft_split.py reads ImageNet and writes data/finetune/split.tsv.
"""

from __future__ import annotations

import re

import numpy as np

MIN_WORD_LEN = 3
N_DEV = 50


def words_of(class_name: str, min_len: int = MIN_WORD_LEN) -> set[str]:
    """Every word of every comma-separated synonym, lower-cased, split on spaces and hyphens, len >= min_len."""
    words = set()
    for synonym in class_name.split(","):
        words.update(w for w in re.split(r"[\s\-]+", synonym.strip().lower()) if len(w) >= min_len)
    return words


def english_of(class_name: str) -> str:
    """The first synonym of an ImageNet class name, the class's English training name."""
    return class_name.split(",")[0].strip()


def pool(all_names: list[str], paper_rows: list[dict], test_rows: list[dict],
         overlap: bool = True, min_len: int = MIN_WORD_LEN) -> tuple[list[dict], list[dict]]:
    """(kept, dropped) rows of `imagenet_index, class_name, english`, sorted by index.

    all_names: the 1,000 ImageNet class names, position = class index. Paper classes never appear in
    either list. `dropped` holds the classes removed by the word-overlap rule, each with the shared words
    in `shared`. overlap=False turns the rule off (only for tests that prove the rule does the dropping);
    min_len changes the shortest word that counts (only to measure what the length rule changes).
    """
    paper = {int(r["imagenet_index"]) for r in paper_rows}
    test_words = set().union(*(words_of(r["class_name"], min_len) for r in test_rows)) if test_rows else set()
    kept, dropped = [], []
    for i, name in enumerate(all_names):
        if i in paper:
            continue
        row = {"imagenet_index": i, "class_name": name, "english": english_of(name)}
        shared = words_of(name, min_len) & test_words if overlap else set()
        if shared:
            dropped.append(dict(row, shared=" ".join(sorted(shared))))
        else:
            kept.append(row)
    return kept, dropped


def split(pool_rows: list[dict], n_dev: int = N_DEV, seed: int = 0) -> list[dict]:
    """The pool rows with a `role` (`dev` or `train`), sorted by index. Dev rows drawn with the seed."""
    rows = sorted(pool_rows, key=lambda r: r["imagenet_index"])
    if not 0 < n_dev < len(rows):
        raise ValueError(f"n_dev must be between 1 and {len(rows) - 1}, got {n_dev}")
    dev = set(np.random.default_rng(seed).choice(len(rows), size=n_dev, replace=False).tolist())
    return [dict(r, role="dev" if k in dev else "train") for k, r in enumerate(rows)]
