import numpy as np
import pytest

from src.compare import bootstrap_ci, center, correct_ranks, cross_cosine, match_gap, permutation_pvalue, similarity, topk_accuracy


def test_center_zero_mean():
    X = np.random.default_rng(0).normal(size=(8, 5)) + 3
    assert np.allclose(center(X).mean(axis=0), 0)


def test_cross_cosine_values_and_shape_check():
    T = np.array([[1.0, 0.0], [0.0, 2.0]])
    P = np.array([[3.0, 0.0], [1.0, 1.0]])
    assert np.allclose(cross_cosine(T, P), [[1, 2 ** -0.5], [0, 2 ** -0.5]])
    with pytest.raises(ValueError):
        cross_cosine(T, P[:1])


def test_aligned_sets_match_despite_modality_offset():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(20, 64))
    T = base + 0.1 * rng.normal(size=base.shape) + 50  # big constant offset between the two sets
    P = base + 0.1 * rng.normal(size=base.shape) - 50
    S = similarity(T, P, centered=True)
    assert topk_accuracy(S, 1) == 1.0
    assert match_gap(S) > 0.5
    assert permutation_pvalue(S, 2000, 0) < 0.001
    assert match_gap(similarity(T, P, centered=False)) < 0.05  # offset hides it without centering


def test_unrelated_sets_are_at_chance():
    rng = np.random.default_rng(2)
    ps, top1 = [], []
    for seed in range(40):
        S = similarity(rng.normal(size=(20, 64)), rng.normal(size=(20, 64)))
        ps.append(permutation_pvalue(S, 200, seed))
        top1.append(topk_accuracy(S, 1))
    assert 0.35 < np.mean(ps) < 0.65
    assert np.mean(top1) < 0.15


def test_topk_counts_rank_of_correct_concept():
    S = np.array([[0.9, 0.1, 0.0], [0.8, 0.5, 0.0], [0.9, 0.8, 0.1]])  # correct ranks: 1st, 2nd, 3rd
    assert correct_ranks(S).tolist() == [1, 2, 3]
    assert topk_accuracy(S, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(S, 2) == pytest.approx(2 / 3)
    assert topk_accuracy(S, 3) == 1.0


def test_bootstrap_ci_brackets_the_share_and_shrinks_with_n():
    hits = np.array([1] * 35 + [0] * 15, dtype=float)  # share 0.70 over 50 concepts
    low, high = bootstrap_ci(hits, 1000, 0)
    assert low < 0.70 < high
    assert 0.12 < high - low < 0.35  # binomial: about +-0.13 for n=50
    low_big, high_big = bootstrap_ci(np.tile(hits, 10), 1000, 0)
    assert high_big - low_big < (high - low) / 2


def test_bootstrap_ci_is_seeded_and_handles_degenerate_input():
    hits = np.random.default_rng(3).integers(0, 2, 40).astype(float)
    assert bootstrap_ci(hits, 500, 7) == bootstrap_ci(hits, 500, 7)
    assert bootstrap_ci(np.ones(50), 500, 0) == (1.0, 1.0)
    with pytest.raises(ValueError):
        bootstrap_ci(np.array([]), 500, 0)
