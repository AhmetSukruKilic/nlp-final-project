"""Compare word-image embeddings T (N,D) with mean photo embeddings P (N,D); row i of both = concept i."""

from __future__ import annotations

import numpy as np


def center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def cross_cosine(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """S[i, j] = cos(T[i], P[j])."""
    if T.ndim != 2 or T.shape != P.shape:
        raise ValueError(f"T and P must be 2-D with equal shape, got {T.shape} and {P.shape}")
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True)
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    return Tn @ Pn.T


def similarity(T: np.ndarray, P: np.ndarray, centered: bool = True) -> np.ndarray:
    """Cosine between words and photo means. Centered: each set has its own mean removed first, so the
    constant text-vs-photo offset does not dominate every cosine."""
    return cross_cosine(center(T), center(P)) if centered else cross_cosine(T, P)


def correct_ranks(S: np.ndarray) -> np.ndarray:
    """Rank of each word's own concept among all photo means; 1 = most similar."""
    return (S > np.diag(S)[:, None]).sum(axis=1) + 1


def topk_accuracy(S: np.ndarray, k: int) -> float:
    """Share of words whose own concept is among the k most similar photo means."""
    return float((correct_ranks(S) <= k).mean())


def match_gap(S: np.ndarray) -> float:
    """Mean cosine of matching pairs minus mean cosine of non-matching pairs."""
    n = len(S)
    diag = np.trace(S) / n
    off = (S.sum() - np.trace(S)) / (n * (n - 1))
    return float(diag - off)


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval for the mean of per-concept values (for example rank-1 hits), resampling
    concepts with replacement. The candidate set and the centering stay fixed: the interval says how much
    the share would move with another draw of concepts, not with another set of candidates."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"need a non-empty 1-D array, got shape {values.shape}")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def permutation_pvalue(S: np.ndarray, n_perm: int, seed: int) -> float:
    """One-sided p for match_gap: shuffle which word goes with which concept, keep S fixed."""
    rng = np.random.default_rng(seed)
    n = len(S)
    obs = match_gap(S)
    cols = np.arange(n)
    total = S.sum()
    ge = 0
    for _ in range(n_perm):
        d = S[rng.permutation(n), cols].sum()
        gap = d / n - (total - d) / (n * (n - 1))
        ge += gap >= obs - 1e-12
    return (1 + ge) / (1 + n_perm)
