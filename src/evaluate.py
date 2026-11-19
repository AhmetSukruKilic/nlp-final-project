"""Centering, retrieval, purity, permutation and bootstrap metrics. See SPEC.md section 6.6."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import K, N_BOOT, N_PERM, SEED
from src.vocab import Vocab


def center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    unit = X / norms
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    return sim


def topk_neighbors(S: np.ndarray, k: int = K) -> np.ndarray:
    # argsort descending, excluding self (diagonal is -inf)
    order = np.argsort(-S, axis=1, kind="stable")
    return order[:, :k]


def retrieval_hits(nbrs: np.ndarray, pairs_idx: np.ndarray) -> np.ndarray:
    """pairs_idx: (P,2) int array of (query, target) indices, directed. Returns (P,) bool hits."""
    hits = np.empty(pairs_idx.shape[0], dtype=bool)
    for i, (q, t) in enumerate(pairs_idx):
        hits[i] = t in nbrs[q]
    return hits


def purity_scores(nbrs: np.ndarray, members_idx: np.ndarray) -> np.ndarray:
    member_set = set(members_idx.tolist())
    scores = np.empty(len(members_idx), dtype=np.float64)
    for i, w in enumerate(members_idx):
        scores[i] = sum(1 for v in nbrs[w] if v in member_set) / nbrs.shape[1]
    return scores


def intrusion_scores(nbrs: np.ndarray, query_idx: np.ndarray, target_idx: np.ndarray) -> np.ndarray:
    target_set = set(target_idx.tolist())
    scores = np.empty(len(query_idx), dtype=np.float64)
    for i, w in enumerate(query_idx):
        scores[i] = sum(1 for v in nbrs[w] if v in target_set) / nbrs.shape[1]
    return scores


def permutation_test(
    X: np.ndarray,
    metric: Callable[[np.ndarray], float],
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> tuple[float, float]:
    """Permute rows of X (reassign direction vectors to words), recompute metric. Returns (p, null_mean)."""
    rng = np.random.default_rng(seed)
    obs = metric(X)
    n = X.shape[0]
    null_scores = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n)
        null_scores[i] = metric(X[perm])
    p = (1 + np.sum(null_scores >= obs)) / (1 + n_perm)
    return float(p), float(null_scores.mean())


def bootstrap_ci(scores: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(scores)
    if n == 0:
        return (float("nan"), float("nan"))
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.integers(0, n, size=n)
        means[i] = scores[sample].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _variant_matrix(direction: np.ndarray, word_mean: np.ndarray, variant: str) -> np.ndarray:
    if variant == "centered":
        return center(direction)
    if variant == "uncentered":
        return direction
    if variant == "no_control":
        return center(word_mean)
    raise ValueError(f"unknown variant: {variant}")


def _directed_pairs(pairs: list[tuple[str, str]], index: dict[str, int]) -> np.ndarray:
    out = []
    for a, b in pairs:
        out.append((index[a], index[b]))
        out.append((index[b], index[a]))
    return np.array(out, dtype=np.int64)


def evaluate(emb_path: Path, vocab: Vocab, variant: str) -> pd.DataFrame:
    data = np.load(emb_path)
    words = list(data["words"])
    assert words == list(vocab.words), "embedding word order does not match vocab canonical order"

    X = _variant_matrix(data["direction"], data["word_mean"], variant)
    S = cosine_matrix(X)
    nbrs = topk_neighbors(S, k=K)
    index = vocab.index()
    n = len(words)

    rows = []

    for relation, pairs in vocab.pairs.items():
        pairs_idx = _directed_pairs(list(pairs), index)
        hits = retrieval_hits(nbrs, pairs_idx)
        chance = K / (n - 1)
        p_perm, null_mean = permutation_test(X, lambda Xp: float(retrieval_hits(topk_neighbors(cosine_matrix(Xp), K), pairs_idx).mean()))
        ci_lo, ci_hi = bootstrap_ci(hits.astype(np.float64))
        rows.append(
            dict(
                variant=variant,
                task_type="retrieval",
                task=relation,
                n=len(hits),
                score=float(hits.mean()),
                chance_analytic=chance,
                chance_perm=null_mean,
                p_perm=p_perm,
                ci_low=ci_lo,
                ci_high=ci_hi,
            )
        )

    for cat_name, members in vocab.categories.items():
        members_idx = np.array([index[w] for w in members], dtype=np.int64)
        scores = purity_scores(nbrs, members_idx)
        chance = (len(members) - 1) / (n - 1)
        p_perm, null_mean = permutation_test(X, lambda Xp: float(purity_scores(topk_neighbors(cosine_matrix(Xp), K), members_idx).mean()))
        ci_lo, ci_hi = bootstrap_ci(scores)
        rows.append(
            dict(
                variant=variant,
                task_type="purity",
                task=cat_name,
                n=len(members_idx),
                score=float(scores.mean()),
                chance_analytic=chance,
                chance_perm=null_mean,
                p_perm=p_perm,
                ci_low=ci_lo,
                ci_high=ci_hi,
            )
        )

    if vocab.pseudowords:
        pseudo_idx = np.array([index[w] for w in vocab.pseudowords], dtype=np.int64)
        real_idx = np.array([i for i in range(n) if i not in set(pseudo_idx.tolist())], dtype=np.int64)
        intr = intrusion_scores(nbrs, real_idx, pseudo_idx)
        chance = len(pseudo_idx) / (n - 1)
        ci_lo, ci_hi = bootstrap_ci(intr)
        rows.append(
            dict(
                variant=variant,
                task_type="pseudo_intrusion",
                task="pseudowords",
                n=len(real_idx),
                score=float(intr.mean()),
                chance_analytic=chance,
                chance_perm=float("nan"),
                p_perm=float("nan"),
                ci_low=ci_lo,
                ci_high=ci_hi,
            )
        )
        pseudo_purity = purity_scores(nbrs, pseudo_idx)
        chance_pp = (len(pseudo_idx) - 1) / (n - 1)
        ci_lo2, ci_hi2 = bootstrap_ci(pseudo_purity)
        rows.append(
            dict(
                variant=variant,
                task_type="purity",
                task="pseudowords",
                n=len(pseudo_idx),
                score=float(pseudo_purity.mean()),
                chance_analytic=chance_pp,
                chance_perm=float("nan"),
                p_perm=float("nan"),
                ci_low=ci_lo2,
                ci_high=ci_hi2,
            )
        )

    for cat_name, decoy_members in vocab.decoys.items():
        members = vocab.categories[cat_name]
        members_idx = np.array([index[w] for w in members], dtype=np.int64)
        decoy_idx = np.array([index[w] for w in decoy_members], dtype=np.int64)
        intr = intrusion_scores(nbrs, members_idx, decoy_idx)
        chance = len(decoy_idx) / (n - 1)
        ci_lo, ci_hi = bootstrap_ci(intr)
        rows.append(
            dict(
                variant=variant,
                task_type="decoy_intrusion",
                task=cat_name,
                n=len(members_idx),
                score=float(intr.mean()),
                chance_analytic=chance,
                chance_perm=float("nan"),
                p_perm=float("nan"),
                ci_low=ci_lo,
                ci_high=ci_hi,
            )
        )

    df = pd.DataFrame(rows)
    df.insert(0, "lang", vocab.lang)
    return df


def dump_neighbors(emb_path: Path, vocab: Vocab, out_path: Path, variant: str = "centered") -> None:
    import json

    data = np.load(emb_path)
    X = _variant_matrix(data["direction"], data["word_mean"], variant)
    S = cosine_matrix(X)
    nbrs = topk_neighbors(S, k=K)
    words = vocab.words
    out = {words[i]: [words[j] for j in nbrs[i]] for i in range(len(words))}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2))
