import pytest

from src.spelling import edit_distance, plain, spelling_similarity


def test_plain_strips_accents_spaces_and_case():
    assert plain("Château") == "chateau"
    assert plain("sac à dos") == "sacados"


def test_edit_distance_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0


def test_similarity_orders_cognates_above_unrelated_words():
    assert spelling_similarity("bikini", "bikini") == 1.0
    assert spelling_similarity("volcán", "volcano") == pytest.approx(1 - 1 / 7)
    assert spelling_similarity("hormiga", "ant") < 0.3
    assert spelling_similarity("муравей", "ant") == 0.0
    with pytest.raises(ValueError):
        spelling_similarity("123", "ant")
