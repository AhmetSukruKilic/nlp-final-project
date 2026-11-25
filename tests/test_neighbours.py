import numpy as np
import pytest

from src.neighbours import class_means, nearest_photos, pick_concepts, pick_examples, rank1_predictions


def test_class_means_averages_each_class():
    X = np.array([[0.0, 2.0], [2.0, 0.0], [4.0, 4.0], [6.0, 8.0]])
    cls = np.array([0, 0, 1, 1])
    assert np.allclose(class_means(X, cls, 2), [[1, 1], [5, 6]])


def test_class_means_rejects_empty_class():
    with pytest.raises(ValueError):
        class_means(np.ones((2, 3)), np.array([0, 0]), 2)


def test_rank1_predictions_matches_run_core_centering():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(10, 32))
    T = base + 0.05 * rng.normal(size=base.shape) + 40   # offset that centering removes
    P = base - 40
    pred = rank1_predictions(T, P)
    assert (pred == np.arange(10)).all()


def test_nearest_photos_returns_closest_first():
    rng = np.random.default_rng(1)
    photos = rng.normal(size=(30, 16))
    words = photos[[4, 17]] + 0.01 * rng.normal(size=(2, 16))
    top = nearest_photos(words, photos, k=3)
    assert top.shape == (2, 3)
    assert top[0, 0] == 4 and top[1, 0] == 17


def test_pick_examples_is_deterministic_and_split():
    correct = np.array([True, False, True, True, False, False, True])
    right, wrong = pick_examples(correct, n=2, seed=3)
    assert len(right) == 2 and len(wrong) == 2
    assert correct[right].all() and not correct[wrong].any()
    assert (right, wrong) == pick_examples(correct, n=2, seed=3)


def test_pick_examples_takes_what_is_available():
    right, wrong = pick_examples(np.array([True, True, True]), n=2, seed=0)
    assert len(right) == 2 and wrong == []


def test_pick_concepts_prefers_english_hits_with_varied_transfer():
    hits = {
        "en": np.array([True, True, True, False, True]),
        "es": np.array([True, False, True, True, False]),
        "zh": np.array([False, False, True, True, False]),
    }
    chosen = pick_concepts(hits, n=3)
    assert 3 not in chosen                     # English miss is never picked
    assert 2 in chosen and (1 in chosen or 4 in chosen)   # widest and narrowest transfer both shown
    assert len(chosen) == len(set(chosen)) == 3
