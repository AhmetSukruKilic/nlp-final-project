import pytest

from src.concepts import load_class_names, sample_concepts


def test_paper_list_has_200_unique_names_and_classes():
    rows = load_class_names()
    assert len(rows) == 200
    assert len({r["word"] for r in rows}) == 200
    assert len({r["imagenet_index"] for r in rows}) == 200
    by_word = {r["word"]: r for r in rows}
    assert by_word["tiger"]["imagenet_index"] == 292 and by_word["tiger"]["wnid"] == "n02129604"


def test_sample_is_seeded_sorted_and_without_repeats():
    a = [c["word"] for c in sample_concepts(50, 0)]
    assert a == [c["word"] for c in sample_concepts(50, 0)]
    assert a == sorted(a) and len(set(a)) == 50
    assert a != [c["word"] for c in sample_concepts(50, 1)]
    assert len(sample_concepts(200, 0)) == 200


def test_sample_size_out_of_range_rejected():
    with pytest.raises(ValueError):
        sample_concepts(201, 0)
    with pytest.raises(ValueError):
        sample_concepts(1, 0)


def test_default_sample_is_translated_and_drawable_in_every_language():
    from fontTools.ttLib import TTFont

    from src.concepts import load_translations
    from src.config import FONTS, LANG_NAMES

    words = [c["word"] for c in sample_concepts()]
    assert load_translations("en")["ant"] == "ant"
    for lang in LANG_NAMES:
        tr = load_translations(lang)
        assert all(tr.get(w) for w in words), lang
        if FONTS[lang].exists():
            cmap = TTFont(FONTS[lang]).getBestCmap()
            assert not [ch for w in words for ch in tr[w] if ch != " " and ord(ch) not in cmap], lang
    with pytest.raises(ValueError):
        load_translations("xx")
