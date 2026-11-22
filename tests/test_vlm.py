import numpy as np
import pytest

from src.vlm import blank_images, layer_rows, token_ranks


def test_blank_images_are_white():
    b = blank_images(2)
    assert b.shape == (2, 224, 224, 3) and b.dtype == np.uint8 and b.min() == 255


def test_token_ranks_takes_best_of_the_given_ids():
    logits = np.array([[0.1, 0.9, 0.5, 0.3], [2.0, 1.0, 0.0, -1.0]])
    assert token_ranks(logits, [[2], [3]]).tolist() == [2, 4]
    assert token_ranks(logits, [[3, 1], [1, 2]]).tolist() == [1, 2]
    with pytest.raises(ValueError):
        token_ranks(logits, [[0]])
    with pytest.raises(ValueError):
        token_ranks(logits, [[0], []])


def test_layer_rows_finds_the_layer_where_two_routes_meet():
    rng = np.random.default_rng(0)
    n, d = 20, 32
    shared = rng.normal(size=(n, d))
    Q = np.stack([rng.normal(size=(n, d)), shared + 0.1 * rng.normal(size=(n, d)) + 5], axis=1)
    C = np.stack([rng.normal(size=(n, d)), shared + 0.1 * rng.normal(size=(n, d)) - 5], axis=1)
    rows = layer_rows(Q, C, n_perm=500)
    assert [r["layer"] for r in rows] == [0, 1]
    assert rows[0]["top1"] < 0.3 and rows[0]["p"] > 0.01
    assert rows[1]["top1"] == 1.0 and rows[1]["median_rank"] == 1.0 and rows[1]["p"] < 0.01
    assert rows[0]["ci_low"] <= rows[0]["top1"] <= rows[0]["ci_high"]
    assert rows[1]["ci_low"] == rows[1]["ci_high"] == 1.0
    with pytest.raises(ValueError):
        layer_rows(Q, C[:, :1])


def test_layer_rows_gives_nan_when_a_set_is_constant():
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(10, 1, 8))
    C = np.tile(rng.normal(size=(1, 1, 8)), (10, 1, 1))  # every concept has the same vector
    row = layer_rows(Q, C, n_perm=50)[0]
    assert np.isnan(row["top1"]) and np.isnan(row["median_rank"]) and np.isnan(row["p"])
    assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])
