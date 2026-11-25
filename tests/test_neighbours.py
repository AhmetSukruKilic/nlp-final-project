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


def test_agreement_with_english_counts_same_concept_even_when_wrong():
    from src.neighbours import agreement_with_english
    truth = np.arange(4)
    pred_en = np.array([0, 1, 3, 3])          # en right on 0, 1, 3; wrong on 2 (picked 3)
    pred_x = np.array([0, 2, 3, 0])           # x right on 0; shares en's wrong pick on 2
    a = agreement_with_english(pred_x, pred_en, truth)
    assert a["same_rank1"] == 0.5             # concepts 0 and 2
    assert a["both_right"] == 0.25            # concept 0
    assert a["en_right_x_wrong"] == 0.5       # concepts 1 and 3
    assert a["x_right_en_wrong"] == 0.0


def test_topk_overlap_is_share_of_shared_photos():
    from src.neighbours import topk_overlap
    top_x = np.array([[1, 2, 3], [7, 8, 9]])
    top_en = np.array([[3, 2, 5], [1, 4, 6]])
    assert np.allclose(topk_overlap(top_x, top_en), [2 / 3, 0])
    with pytest.raises(ValueError):
        topk_overlap(top_x, top_en[:, :2])


def test_chance_agreement_rises_when_picks_pile_on_one_concept():
    from src.neighbours import agreement_with_english
    truth = np.arange(4)
    spread = agreement_with_english(np.array([0, 1, 2, 3]), np.array([1, 2, 3, 0]), truth)
    piled = agreement_with_english(np.array([0, 0, 0, 0]), np.array([0, 0, 0, 1]), truth)
    assert spread["chance_same_rank1"] == 0.25          # uniform picks over 4 concepts
    assert piled["chance_same_rank1"] == 0.75           # 1.0 * 0.75 on concept 0
