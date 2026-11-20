"""Centering, retrieval, purity, length-stratified permutation tests and standard errors. See SPEC.md section 6.6."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import K, N_PERM, N_SUBSETS, SEED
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


def length_terciles(words: Sequence[str]) -> np.ndarray:
    """Word-length tercile (0,1,2) of each word, length in characters, cut points at the 1/3 and 2/3
    quantiles of the vocabulary's lengths. Ties stay together, so a tercile can be larger or empty
    (all zh characters have length 1 and fall in one stratum)."""
    lengths = np.array([len(w) for w in words], dtype=np.float64)
    cuts = np.quantile(lengths, [1 / 3, 2 / 3])
    return np.searchsorted(cuts, lengths, side="left").astype(np.int64)


def _permute_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    perm = np.arange(len(strata))
    for g in np.unique(strata):
        idx = np.flatnonzero(strata == g)
        perm[idx] = idx[rng.permutation(len(idx))]
    return perm


def permutation_test(
    nbrs: np.ndarray,
    metric: Callable[[np.ndarray], float],
    strata: np.ndarray | None = None,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> tuple[float, float]:
    """Paper protocol: keep the vectors fixed and shuffle word labels within word-length terciles
    (`strata`), recompute the metric, one-sided p = (1 + #{null >= obs}) / (1 + n_perm).

    Shuffling labels is done on the neighbor table: if word i now carries the vector of word perm[i],
    its neighbors are the words now carrying the vectors in nbrs[perm[i]], i.e. inv[nbrs[perm[i]]].
    Returns (p, null_mean)."""
    n = nbrs.shape[0]
    strata = np.zeros(n, dtype=np.int64) if strata is None else strata
    rng = np.random.default_rng(seed)
    obs = metric(nbrs)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = _permute_within(strata, rng)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(n)
        null[i] = metric(inv[nbrs[perm]])
    p = (1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)
    return float(p), float(null.mean())


def binomial_se(hits: np.ndarray) -> float:
    """Paper: binomial standard error for top-10 accuracy."""
    n = len(hits)
    if n == 0:
        return float("nan")
    p = float(np.mean(hits))
    return float(np.sqrt(p * (1 - p) / n))


def vocab_subset_neighbors(X: np.ndarray, n_sub: int = N_SUBSETS, frac: float = 0.8, seed: int = SEED,
                           k: int = K) -> list[tuple[np.ndarray, np.ndarray]]:
    """Paper: "we recompute scores on 1,000 random subsets of 80% of the words". For each subset of
    the vocabulary, neighbors are recomputed among the subset words only. Returns a list of
    (in_subset bool mask (N,), neighbor table (N,k) in global indices, rows outside the subset = -1)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = int(round(frac * n))
    out = []
    for _ in range(n_sub):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        local = topk_neighbors(cosine_matrix(X[idx]), k=k)
        table = np.full((n, k), -1, dtype=np.int64)
        table[idx] = idx[local]
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        out.append((mask, table))
    return out


def subset_se(subsets: list[tuple[np.ndarray, np.ndarray]], query_idx: np.ndarray, target_idx: np.ndarray) -> float:
    """SE of an intrusion/purity score: std of the score over vocabulary subsets (queries and targets
    restricted to words in the subset)."""
    vals = []
    for mask, table in subsets:
        q = query_idx[mask[query_idx]]
        t = target_idx[mask[target_idx]]
        if len(q) == 0:
            continue
        vals.append(intrusion_scores(table, q, t).mean())
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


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


def _row(variant, task_type, task, n, score, chance, null_mean, p, se) -> dict:
    return dict(variant=variant, task_type=task_type, task=task, n=n, score=score,
                chance_analytic=chance, chance_perm=null_mean, p_perm=p, se=se)


def evaluate(emb_path: Path, vocab: Vocab, variant: str, n_perm: int = N_PERM) -> pd.DataFrame:
    """Metrics per SPEC 6.6 with the paper's statistics: label shuffles within word-length terciles
    (2,000 permutations, one-sided, uncorrected), binomial SE for retrieval, 80%-subset SE for
    purity and intrusion. Retrieval also gets the length-stratified shuffle (the paper judges
    retrieval against the untrained ViT-B instead; both are reported)."""
    data = np.load(emb_path)
    words = list(data["words"])
    assert words == list(vocab.words), "embedding word order does not match vocab canonical order"

    X = _variant_matrix(data["direction"], data["word_mean"], variant)
    nbrs = topk_neighbors(cosine_matrix(X), k=K)
    strata = length_terciles(words)
    subsets = vocab_subset_neighbors(X)
    index = vocab.index()
    n = len(words)
    rows = []

    def perm(metric):
        return permutation_test(nbrs, metric, strata=strata, n_perm=n_perm)

    for relation, pairs in vocab.pairs.items():
        pairs_idx = _directed_pairs(list(pairs), index)
        hits = retrieval_hits(nbrs, pairs_idx)
        p_perm, null_mean = perm(lambda nb: float(retrieval_hits(nb, pairs_idx).mean()))
        rows.append(_row(variant, "retrieval", relation, len(hits), float(hits.mean()), K / (n - 1),
                         null_mean, p_perm, binomial_se(hits)))

    def purity_rows(task_type, task, members_idx, target_idx=None):
        target = members_idx if target_idx is None else target_idx
        scores = intrusion_scores(nbrs, members_idx, target)
        chance = (len(target) - (1 if target_idx is None else 0)) / (n - 1)
        p_perm, null_mean = perm(lambda nb: float(intrusion_scores(nb, members_idx, target).mean()))
        se = subset_se(subsets, members_idx, target)
        rows.append(_row(variant, task_type, task, len(members_idx), float(scores.mean()), chance,
                         null_mean, p_perm, se))

    for cat_name, members in vocab.categories.items():
        purity_rows("purity", cat_name, np.array([index[w] for w in members], dtype=np.int64))

    if vocab.pseudowords:
        pseudo_idx = np.array([index[w] for w in vocab.pseudowords], dtype=np.int64)
        pseudo_set = set(pseudo_idx.tolist())
        real_idx = np.array([i for i in range(n) if i not in pseudo_set], dtype=np.int64)
        purity_rows("pseudo_intrusion", "pseudowords", real_idx, pseudo_idx)
        purity_rows("purity", "pseudowords", pseudo_idx)

    for cat_name, decoy_members in vocab.decoys.items():
        members_idx = np.array([index[w] for w in vocab.categories[cat_name]], dtype=np.int64)
        decoy_idx = np.array([index[w] for w in decoy_members], dtype=np.int64)
        purity_rows("decoy_intrusion", cat_name, members_idx, decoy_idx)

    df = pd.DataFrame(rows)
    df.insert(0, "lang", vocab.lang)
    return df


def dump_neighbors(emb_path: Path, vocab: Vocab, out_path: Path, variant: str = "centered") -> None:
    import json

    data = np.load(emb_path)
    X = _variant_matrix(data["direction"], data["word_mean"], variant)
    nbrs = topk_neighbors(cosine_matrix(X), k=K)
    words = vocab.words
    out = {words[i]: [words[j] for j in nbrs[i]] for i in range(len(words))}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2))
