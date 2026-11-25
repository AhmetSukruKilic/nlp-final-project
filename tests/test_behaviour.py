import numpy as np
import pytest

from src.behaviour import is_correct, names_of, summarize


def test_names_of_takes_synonyms_and_translations():
    names = names_of("accordion, piano accordion, squeeze box", ["acordeón", "手风琴", "accordion"])
    assert names == ["accordion", "piano accordion", "squeeze box", "acordeón", "手风琴"]


def test_is_correct_matches_whole_words_and_plurals():
    names = ["fly", "mosca", "муха", "苍蝇"]
    assert is_correct("Fly", names)
    assert is_correct("A fly.", names)
    assert is_correct("flies", names) is False  # only s/es plurals
    assert is_correct("Flys", names)
    assert is_correct("butterfly", names) is False  # whole word only
    assert is_correct("Муха", names)
    assert is_correct("这是苍蝇。", names)  # substring for Han
    assert is_correct("", names) is False


def test_is_correct_handles_multiword_names():
    assert is_correct("piano accordion", ["accordion", "piano accordion"])
    assert is_correct("A washing machine", ["washer", "washing machine"])
    assert is_correct("machine", ["washing machine"]) is False


def test_summarize_counts_the_two_by_two():
    correct = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    hit = np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
    s = summarize(correct, hit)
    assert (s["both"], s["only_correct"], s["only_hit"], s["neither"]) == (2, 1, 1, 4)
    assert s["n"] == 8 and s["correct"] == pytest.approx(3 / 8) and s["hit_rank1"] == pytest.approx(3 / 8)
    assert s["agreement"] == pytest.approx(6 / 8)
    assert 0 < s["p"] <= 1
    with pytest.raises(ValueError):
        summarize(correct, hit[:-1])
