import json

import numpy as np

from scripts.textrate_fetch import cap_rows, classes_from_manifest, select_rows, shards_for
from src.config import PHOTO_MANIFEST


def test_classes_from_manifest_seed0():
    classes = classes_from_manifest(json.loads(PHOTO_MANIFEST.read_text()))
    assert [(c["word"], c["imagenet_index"]) for c in classes] == [
        ("accordion", 401), ("acorn", 988), ("backpack", 414), ("bikini", 445), ("castle", 483),
        ("crib", 520), ("jay", 17), ("leopard", 288), ("pelican", 144), ("scorpion", 71)]


def test_select_rows_keeps_only_classes():
    labels = np.array([5, 401, 7, 988, 401, 999, 17])
    out = select_rows(labels, {401: 0, 988: 1, 17: 6}, None)
    assert out == [(1, 0), (3, 1), (4, 0), (6, 6)]


def test_select_rows_limit_per_class():
    labels = np.array([1, 2, 1, 1, 2, 1, 2, 2, 3])
    out = select_rows(labels, {1: 0, 2: 1}, 2)
    assert out == [(0, 0), (1, 1), (2, 0), (4, 1)]
    rows = [r for r, _ in out]
    assert rows == sorted(rows)


def test_select_rows_empty():
    assert select_rows(np.array([3, 4, 5]), {1: 0}, None) == []
    assert select_rows(np.array([], dtype=np.int64), {1: 0}, 50) == []


def test_shards_for_sorted_ranges():
    ranges = [(0, 24), (24, 49), (50, 74), (975, 999)]
    assert shards_for(ranges, [17, 24, 988]) == {0: [17, 24], 1: [24], 3: [988]}
    assert shards_for(ranges, [500]) == {}


def test_cap_rows_counts_across_shards():
    taken = np.zeros(2, int)
    assert cap_rows([(0, 0), (1, 0), (2, 1)], taken, 2) == [(0, 0), (1, 0), (2, 1)]
    assert cap_rows([(0, 0), (1, 1), (2, 1)], taken, 2) == [(1, 1)]
    assert taken.tolist() == [2, 2]
    assert len(cap_rows([(5, 0), (6, 1)], np.zeros(2, int), None)) == 2
