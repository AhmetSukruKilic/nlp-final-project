import numpy as np
import pandas as pd
import pytest

from src.compare import correct_ranks, similarity
from src.ft_compare import (base_best_layer, behaviour_hits, paired_diff_ci, per_concept_hits, pooled_ci,
                            table)
from src.vlm import layer_rows

rng = np.random.default_rng(0)


def test_per_concept_hits_match_layer_rows():
    n, L, D = 12, 3, 8
    C = rng.normal(size=(n, L, D))
    Q = C + rng.normal(scale=1.5, size=(n, L, D))
    rows = layer_rows(Q, C, n_perm=10)
    for layer in range(L):
        assert per_concept_hits(Q, C, layer).mean() == pytest.approx(rows[layer]["top1"])
        assert (per_concept_hits(Q, C, layer) == (correct_ranks(similarity(Q[:, layer], C[:, layer])) == 1)).all()


def test_pooled_interval_contains_mean_and_seed_sd():
    h = rng.random((3, 50)) < 0.4
    r = pooled_ci(h, n_boot=500)
    assert r["ci_low"] <= r["value"] <= r["ci_high"]
    assert r["value"] == pytest.approx(h.mean())
    assert r["seed_sd"] == pytest.approx(h.mean(axis=1).std(ddof=1))
    assert np.isnan(pooled_ci(h[0], n_boot=100)["seed_sd"]) and pooled_ci(h[0], n_boot=100)["n_seeds"] == 1


def test_paired_diff_of_identical_inputs_is_zero():
    b = rng.random(50) < 0.5
    r = paired_diff_ci(np.stack([b, b, b]), b, n_boot=200)
    assert r == {"diff": 0.0, "diff_low": 0.0, "diff_high": 0.0}
    with pytest.raises(ValueError):
        paired_diff_ci(b[:10], b)


def _layers(lang_tops):
    rows = [{"readout": "last", "pair": "pixels_photo", "lang": lang, "layer": i, "top1": t}
            for lang, tops in lang_tops.items() for i, t in enumerate(tops)]
    rows.append({"readout": "last", "pair": "pixels_text", "lang": "es", "layer": 0, "top1": 0.99})
    return pd.DataFrame(rows)


def test_best_layer_from_base_only_ties_lowest():
    base = _layers({"es": [np.nan, 0.2, 0.5, 0.5, 0.1]})
    assert base_best_layer(base, "es") == 2
    # Negative case: an adapter whose own best layer is 4 still gets the base layer, because table() takes
    # the layer from the base hits it is given.
    hits_base = {("pixels_photo_best", "es"): (np.array([1, 0, 1, 0], bool), 2)}
    hits_ad = {("pixels_photo_best", "es"): (np.array([1, 1, 1, 0], bool), 4)}
    d = table(hits_base, {"lm": [hits_ad]}, n_boot=50)
    assert set(d.layer) == {2}
    assert d[d.model == "lm"].value.item() == 0.75 and d[d.model == "lm"]["diff"].item() == 0.25


def test_behaviour_hits_order_and_checks():
    beh = pd.DataFrame({"lang": ["es", "es", "fr"], "route": "pixels", "ask": "english",
                        "word": ["b", "a", "a"], "correct_en": [True, False, True]})
    assert behaviour_hits(beh, ["a", "b"], "es", "pixels", "english", "correct_en").tolist() == [False, True]
    with pytest.raises(ValueError):
        behaviour_hits(beh, ["a", "b", "c"], "es", "pixels", "english", "correct_en")
