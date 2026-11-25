import numpy as np
import pytest

from src.conflict import conflict_rows, derangement, leave_one_out, nonword, overlay_word


def test_derangement_moves_every_index_and_is_seeded():
    d = derangement(50, seed=0)
    assert sorted(d.tolist()) == list(range(50))
    assert (d != np.arange(50)).all()
    assert (d == derangement(50, seed=0)).all()
    assert not (d == derangement(50, seed=1)).all()
    with pytest.raises(ValueError):
        derangement(1, seed=0)


def test_overlay_word_pastes_a_white_label_at_the_bottom():
    photo = np.zeros((224, 224, 3), dtype=np.uint8)
    word = np.full((224, 224, 3), 255, dtype=np.uint8)
    word[100:120, 80:140] = 0  # the "text"
    out = overlay_word(photo, word, margin=6, bottom=8)
    assert out.shape == photo.shape and out.dtype == np.uint8
    assert photo.max() == 0  # input untouched
    box = out[224 - 8 - 32:224 - 8, 74:146]  # 20 rows of text + 2 * 6 margin, 60 cols + 2 * 6
    assert (box == word[94:126, 74:146]).all()
    assert out[:224 - 8 - 32].max() == 0 and out[224 - 8:].max() == 0  # rest of the photo unchanged
    assert out[:, :74].max() == 0 and out[:, 146:].max() == 0
    with pytest.raises(ValueError):
        overlay_word(photo, np.full_like(word, 255))  # no text


def test_nonword_has_the_right_length_and_avoids_what_it_must():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = nonword(3, "abc", {"abc", "cab"}, rng)
        assert len(s) == 3 and set(s) <= set("abc") and s not in {"abc", "cab"}
    with pytest.raises(ValueError):
        nonword(2, "", set(), rng)


def test_leave_one_out_removes_one_photo_from_each_mean():
    rng = np.random.default_rng(0)
    photos = rng.normal(size=(3, 5, 2, 4))  # concepts, photos, layers, D
    means = photos.mean(axis=1)
    out = leave_one_out(means, photos[:, 0], np.array([5, 5, 5]))
    assert np.allclose(out, photos[:, 1:].mean(axis=1))


def test_conflict_rows_tells_written_from_pictured():
    rng = np.random.default_rng(0)
    n, d = 20, 32
    C = rng.normal(size=(n, 1, d))
    written = derangement(n, seed=0)
    pictured_wins = C + 0.05 * rng.normal(size=C.shape)
    written_wins = C[written] + 0.05 * rng.normal(size=C.shape)
    a = conflict_rows(pictured_wins, C, written, n_perm=200)[0]
    b = conflict_rows(written_wins, C, written, n_perm=200)[0]
    assert a["layer"] == 0 and a["n"] == n
    assert a["share_pictured"] == 1.0 and a["share_written"] == 0.0 and a["p"] > 0.5
    assert b["share_written"] == 1.0 and b["share_pictured"] == 0.0 and b["p"] < 0.01
    assert b["written_ci_low"] == b["written_ci_high"] == 1.0
    assert a["pictured_ci_low"] <= a["share_pictured"] <= a["pictured_ci_high"]
