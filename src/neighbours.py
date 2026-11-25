"""Pick example words and their nearest photos, for looking at what a model matches a word image to.

Same scoring as scripts/run_core.py: a word is "right" when its own concept's mean photo embedding is the
most similar of all concepts (rank 1, centered cosine). Nearest single photos use the centering of
scripts/nearest_photos.py: words over their language, photos over all photos.
"""

from __future__ import annotations

import numpy as np

from src.compare import center, similarity


def class_means(photo_emb: np.ndarray, photo_class: np.ndarray, n_classes: int) -> np.ndarray:
    """(n_classes, D) mean embedding of each class's photos."""
    counts = np.bincount(photo_class, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"no photos for classes {np.flatnonzero(counts == 0).tolist()}")
    sums = np.zeros((n_classes, photo_emb.shape[1]), dtype=float)
    np.add.at(sums, photo_class, photo_emb)
    return sums / counts[:, None]


def rank1_predictions(words: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Index of the concept each word image is matched to (argmax of centered cosine)."""
    return similarity(words, means, centered=True).argmax(axis=1)


def _unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def nearest_photos(words: np.ndarray, photos: np.ndarray, k: int) -> np.ndarray:
    """(n_words, k) indices of the most similar single photos, closest first."""
    S = _unit(center(words)) @ _unit(center(photos)).T
    return np.argsort(-S, axis=1)[:, :k]


def pick_examples(correct: np.ndarray, n: int, seed: int) -> tuple[list[int], list[int]]:
    """Up to n right and n wrong word indices, drawn at random but reproducibly, each list sorted."""
    rng = np.random.default_rng(seed)

    def draw(pool: np.ndarray) -> list[int]:
        take = min(n, len(pool))
        return sorted(int(i) for i in rng.choice(pool, size=take, replace=False)) if take else []

    return draw(np.flatnonzero(correct)), draw(np.flatnonzero(~correct))


def pick_concepts(hits: dict[str, np.ndarray], n: int) -> list[int]:
    """n concepts the model gets right in English, spread over how many other languages it also gets.

    Sorted by the number of other languages right, then taken at evenly spaced positions, so the
    cross-language view shows both words that transfer everywhere and words that transfer nowhere.
    """
    others = [lang for lang in hits if lang != "en"]
    candidates = np.flatnonzero(hits["en"])
    if len(candidates) == 0:
        return []
    transfer = np.array([sum(bool(hits[lang][i]) for lang in others) for i in candidates])
    ordered = candidates[np.argsort(-transfer, kind="stable")]
    if len(ordered) <= n:
        return [int(i) for i in ordered]
    positions = np.unique(np.round(np.linspace(0, len(ordered) - 1, n)).astype(int))
    return [int(ordered[p]) for p in positions]


def agreement_with_english(pred_x: np.ndarray, pred_en: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """How a language's rank-1 picks relate to English's, as shares of concepts.

    same_rank1 counts shared wrong picks too: a word that fails the same way as its English version is
    evidence the model treats the two images alike, whatever the reason (meaning or spelling).
    chance_same_rank1 is the agreement expected if the two languages picked independently with their
    observed frequencies; it exceeds 1/n when a model piles many words onto a few hub concepts.
    """
    right_x, right_en = pred_x == truth, pred_en == truth
    n = len(truth)
    chance = float((np.bincount(pred_x, minlength=n) / n) @ (np.bincount(pred_en, minlength=n) / n))
    return {"same_rank1": float((pred_x == pred_en).mean()),
            "both_right": float((right_x & right_en).mean()),
            "en_right_x_wrong": float((right_en & ~right_x).mean()),
            "x_right_en_wrong": float((right_x & ~right_en).mean()),
            "chance_same_rank1": chance}


def topk_overlap(top_x: np.ndarray, top_en: np.ndarray) -> np.ndarray:
    """Per word, the share of its k nearest photos that are also among its English version's k nearest."""
    if top_x.shape != top_en.shape:
        raise ValueError(f"top-k arrays differ in shape: {top_x.shape} and {top_en.shape}")
    k = top_x.shape[1]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(top_x.tolist(), top_en.tolist())])
