import numpy as np
import pandas as pd
import pytest

from src.decode_eval import (chance_levels, decode_jobs, label_diversity, outcome_summary, outcomes,
                             restricted_labels)


def _examples() -> pd.DataFrame:
    return pd.DataFrame([
        {"model": "m", "view": "language", "lang": "es", "word": "badger", "shown": "tejón", "rank1_concept": "wool"},
        {"model": "m", "view": "language", "lang": "es", "word": "lemon", "shown": "limón", "rank1_concept": "lemon"},
        {"model": "m", "view": "concept", "lang": "es", "word": "lemon", "shown": "limón", "rank1_concept": "lemon"},
        {"model": "m", "view": "concept", "lang": "fr", "word": "lemon", "shown": "citron", "rank1_concept": "lemon"},
        {"model": "other", "view": "language", "lang": "es", "word": "ant", "shown": "hormiga", "rank1_concept": "ant"},
    ])


def test_decode_jobs_dedupes_and_marks_right():
    jobs = decode_jobs(_examples(), "m")
    assert list(zip(jobs["lang"], jobs["word"])) == [("es", "badger"), ("es", "lemon"), ("fr", "lemon")]
    assert jobs["right"].tolist() == [False, True, True]
    assert jobs["views"].tolist() == ["language", "concept;language", "concept"]


def test_decode_jobs_rejects_unknown_model():
    with pytest.raises(ValueError):
        decode_jobs(_examples(), "missing")


def test_restricted_labels_ignores_untested_classes():
    logits = np.zeros((2, 6))
    logits[0, [0, 2, 5]] = [9.0, 1.0, 3.0]     # class 0 wins overall but is not tested
    logits[1, [2, 4]] = [5.0, 1.0]
    tested = np.array([2, 4, 5])
    assert restricted_labels(logits, tested).tolist() == [2, 0]   # positions in `tested`


def test_outcomes_true_pick_neither():
    label = np.array([0, 1, 2, 3])
    true = np.array([0, 0, 0, 3])
    pick = np.array([1, 1, 1, 3])                # last one is a right word: true == pick
    assert outcomes(label, true, pick).tolist() == ["true", "pick", "neither", "true"]


def test_chance_levels_uniform_and_empirical():
    pool = np.array([0, 0, 0, 1])                # classifier says class 0 three times out of four
    ch = chance_levels(pool, true=np.array([0, 1]), pick=np.array([1, 2]), n_classes=4)
    assert ch["chance_uniform"] == pytest.approx(0.25)
    assert ch["chance_true_empirical"] == pytest.approx((0.75 + 0.25) / 2)
    assert ch["chance_pick_empirical"] == pytest.approx((0.25 + 0.0) / 2)


def test_outcome_summary_shares_sum_to_one_with_intervals():
    df = pd.DataFrame({"lang": ["es"] * 4 + ["fr"] * 2,
                       "outcome": ["true", "pick", "pick", "neither", "neither", "neither"]})
    s = outcome_summary(df, n_boot=200, seed=0).set_index("lang")
    assert s.loc["es", "n"] == 4
    assert s.loc["es", "pick"] == pytest.approx(0.5)
    assert np.allclose(s[["true", "pick", "neither"]].sum(axis=1), 1.0)
    assert s.loc["es", "pick_ci_low"] <= 0.5 <= s.loc["es", "pick_ci_high"]
    assert s.loc["fr", "neither_ci_low"] == s.loc["fr", "neither_ci_high"] == 1.0


def test_label_diversity():
    assert label_diversity(np.array([3, 3, 3, 3])) == pytest.approx(0.25)
    assert label_diversity(np.array([1, 2, 3])) == pytest.approx(1.0)
