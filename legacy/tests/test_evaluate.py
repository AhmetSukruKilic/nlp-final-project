import numpy as np
import pytest

from src.evaluate import (
    binomial_se,
    length_terciles,
    center,
    cosine_matrix,
    permutation_test,
    purity_scores,
    retrieval_hits,
    topk_neighbors,
)
from src.chinese_visual_control import partial_spearman
from src.vocab import Vocab, validate_vocab


def test_center_gives_zero_column_means():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 5))
    Xc = center(X)
    assert np.allclose(Xc.mean(axis=0), 0.0, atol=1e-10)


def test_retrieval_perfect_for_near_duplicate_pairs():
    rng = np.random.default_rng(1)
    base = rng.standard_normal((10, 8))
    X = np.empty((20, 8))
    X[0::2] = base
    X[1::2] = base + rng.standard_normal((10, 8)) * 0.001  # near-duplicate partner
    S = cosine_matrix(X)
    nbrs = topk_neighbors(S, k=10)
    pairs_idx = np.array([[2 * i, 2 * i + 1] for i in range(10)] + [[2 * i + 1, 2 * i] for i in range(10)])
    hits = retrieval_hits(nbrs, pairs_idx)
    assert hits.mean() == 1.0


def test_permutation_pvalue_for_random_embeddings_is_usually_not_significant():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((30, 8))
    pairs_idx = np.array([[0, 1], [1, 0]])

    nbrs = topk_neighbors(cosine_matrix(X), k=5)
    p, _ = permutation_test(nbrs, lambda nb: float(retrieval_hits(nb, pairs_idx).mean()), n_perm=200, seed=0)
    assert p > 0.01  # not a tiny p-value for pure noise


def test_label_shuffle_on_neighbor_table_equals_recomputing_from_permuted_vectors():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((25, 6))
    perm = rng.permutation(25)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(25)
    nbrs = topk_neighbors(cosine_matrix(X), k=5)
    direct = topk_neighbors(cosine_matrix(X[perm]), k=5)
    assert np.array_equal(np.sort(inv[nbrs[perm]], axis=1), np.sort(direct, axis=1))


def test_permutation_stays_within_length_terciles():
    from src.evaluate import _permute_within

    words = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"] * 3
    strata = length_terciles(words)
    perm = _permute_within(strata, np.random.default_rng(0))
    assert np.array_equal(strata[perm], strata)
    assert binomial_se(np.array([1, 0, 1, 0])) == pytest.approx(0.25)


def test_purity_perfect_for_clustered_toy_set():
    rng = np.random.default_rng(3)
    cluster_a = rng.standard_normal((1, 4)) + np.zeros((1, 4))
    members = np.tile(cluster_a, (12, 1)) + rng.standard_normal((12, 4)) * 0.001
    others = rng.standard_normal((20, 4)) * 10  # far away
    X = np.vstack([members, others])
    S = cosine_matrix(X)
    nbrs = topk_neighbors(S, k=10)
    members_idx = np.arange(12)
    scores = purity_scores(nbrs, members_idx)
    assert scores.mean() == pytest.approx(1.0)


def test_partial_spearman_q1_matches_closed_formula():
    rng = np.random.default_rng(4)
    n = 200
    z = rng.standard_normal(n)
    x = z * 0.6 + rng.standard_normal(n) * 0.5
    y = z * 0.7 + rng.standard_normal(n) * 0.5

    from scipy.stats import rankdata

    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    r_xy = np.corrcoef(rx, ry)[0, 1]
    r_xz = np.corrcoef(rx, rz)[0, 1]
    r_yz = np.corrcoef(ry, rz)[0, 1]
    expected = (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2) * (1 - r_yz**2))

    got = partial_spearman(x, y, z.reshape(-1, 1))
    assert got == pytest.approx(expected, abs=1e-9)


def test_validate_vocab_rejects_duplicates():
    v = Vocab(
        lang="en",
        words=("a", "b", "a"),
        pairs={},
        categories={},
        decoys={},
        pseudowords=(),
        translations={},
    )
    with pytest.raises(ValueError):
        validate_vocab(v)


def test_fast_partial_stat_matches_partial_spearman():
    from src.chinese_visual_control import _make_partial_stat

    rng = np.random.default_rng(5)
    n = 300
    Z = rng.standard_normal((n, 2))
    x = (Z[:, 0] + rng.standard_normal(n) > 0).astype(float)
    y = Z[:, 1] * 0.5 + x * 0.3 + rng.standard_normal(n)
    assert _make_partial_stat(x, Z)(y) == pytest.approx(partial_spearman(x, y, Z), abs=1e-9)
    assert _make_partial_stat(x, None)(y) == pytest.approx(partial_spearman(x, y, None), abs=1e-9)


def test_relation_matrix_en_single_relation_excludes_other_relations():
    from src.chinese_visual_control import relation_matrix

    v = Vocab(
        lang="en",
        words=("a", "b", "c", "d", "e"),
        pairs={"synonym": (("a", "b"),), "country_capital": (("c", "d"),)},
        categories={},
        decoys={},
        pseudowords=(),
        translations={},
    )
    M = relation_matrix(v, v.words, "country_capital")
    assert M[2, 3] == 1 and M[3, 2] == 1
    assert M[0, 1] == -1  # synonym pair dropped
    assert M[0, 4] == 0
