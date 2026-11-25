import pytest

from src.ft_split import english_of, pool, split, words_of

NAMES = ["tiger, Panthera tigris", "tiger shark, Galeocerdo cuvieri", "great white shark", "bird of prey",
         "cup", "hammerhead, hammerhead shark", "jack-o'-lantern", "goldfish, Carassius auratus"]
PAPER = [{"imagenet_index": 0, "class_name": NAMES[0]}, {"imagenet_index": 4, "class_name": NAMES[4]}]


def test_words_of_splits_synonyms_spaces_and_hyphens():
    assert words_of("Tiger shark, Galeocerdo cuvieri") == {"tiger", "shark", "galeocerdo", "cuvieri"}
    assert words_of("jack-o'-lantern") == {"jack", "lantern"}  # "o'" is shorter than 3
    assert english_of("tiger shark, Galeocerdo cuvieri") == "tiger shark"


def test_paper_class_never_survives():
    kept, dropped = pool(NAMES, PAPER, test_rows=[])
    indices = {r["imagenet_index"] for r in kept + dropped}
    assert 0 not in indices and 4 not in indices
    assert len(kept) == len(NAMES) - len(PAPER)


def test_overlap_drops_tiger_shark():
    kept, dropped = pool(NAMES, PAPER, test_rows=[PAPER[0]])
    assert "tiger shark, Galeocerdo cuvieri" in {r["class_name"] for r in dropped}
    assert "tiger shark, Galeocerdo cuvieri" not in {r["class_name"] for r in kept}
    assert dropped[0]["shared"] == "tiger"


def test_tiger_shark_survives_without_matching_test_word():
    kept, _ = pool(NAMES, PAPER, test_rows=[PAPER[1]])  # test word "cup" only
    assert "tiger shark, Galeocerdo cuvieri" in {r["class_name"] for r in kept}


def test_short_words_never_cause_a_drop():
    kept, dropped = pool(NAMES, PAPER, test_rows=[{"imagenet_index": 99, "class_name": "cup of tea, a"}])
    assert "bird of prey" in {r["class_name"] for r in kept}
    assert dropped == []


def test_split_is_deterministic_with_exact_dev_count():
    rows = [{"imagenet_index": i, "class_name": f"c{i}", "english": f"c{i}"} for i in range(100, 0, -1)]
    a, b = split(rows, n_dev=10, seed=0), split(list(reversed(rows)), n_dev=10, seed=0)
    assert a == b
    assert sum(r["role"] == "dev" for r in a) == 10 and len(a) == 100
    assert [r["imagenet_index"] for r in a] == sorted(r["imagenet_index"] for r in a)
    assert a != split(rows, n_dev=10, seed=1)
    with pytest.raises(ValueError):
        split(rows, n_dev=100)


def test_without_overlap_rule_tiger_shark_gets_through():
    kept, dropped = pool(NAMES, PAPER, test_rows=[PAPER[0]], overlap=False)
    assert "tiger shark, Galeocerdo cuvieri" in {r["class_name"] for r in kept}
    assert dropped == []
