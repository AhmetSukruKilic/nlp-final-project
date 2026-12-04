"""src.layers on synthetic data with a known answer."""

import numpy as np
import pandas as pd

from src.layers import COLUMNS, block_rows, check_last_block, onset, onset_table


def _planted(n=50, L=3, D=16, seed=0):
    """Block 1: queries are noise. Blocks 2..L: query i = candidate i plus small noise."""
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(n, L, D))
    Q = rng.normal(size=(n, L, D))
    Q[:, 1:] = C[:, 1:] + 0.01 * rng.normal(size=(n, L - 1, D))
    return {"en": Q, "photo": C}


def test_block_rows_planted_signal():
    rows = block_rows("m", _planted(), [("en", "photo")])
    df = pd.DataFrame(rows)
    assert list(df.columns) == COLUMNS
    assert df.block.tolist() == [1, 2, 3]
    assert df.top1.iloc[0] < 0.2
    assert df.top1.iloc[1] == 1.0 and df.top1.iloc[2] == 1.0
    assert (df.pair == "en_photo").all() and (df.n == 50).all()


def _metrics(top1):
    return pd.DataFrame({"model": ["m", "m"], "pair": ["en_photo", "en_photo"], "variant": ["centered", "raw"],
                         "top1": [top1, 0.0]})


def test_check_last_block_match_and_mismatch():
    df = pd.DataFrame(block_rows("m", _planted(), [("en", "photo")]))
    assert check_last_block(df, _metrics(1.0)) == []
    assert len(check_last_block(df, _metrics(0.98))) == 1


def test_onset_needs_staying_above_chance():
    # above at block 2, drops at 3, above from 4 on: onset is 4
    r = onset([1, 2, 3, 4, 5], [0, .1, 0, .3, .6], [0, .05, 0, .1, .4], n_blocks=5)
    assert r == {"onset_block": 4, "onset_rel": 0.8, "block_at_0.5": 5}


def test_onset_never_and_nan():
    r = onset([0, 1, 2], [np.nan, .1, .1], [np.nan, .05, 0.0], n_blocks=2)
    assert r == {"onset_block": None, "onset_rel": None, "block_at_0.5": None}
    r = onset([0, 1, 2], [np.nan, .1, .2], [np.nan, .05, .06], n_blocks=2)
    assert r["onset_block"] == 1


def test_onset_table_one_row_per_model_lang():
    df = pd.DataFrame({"model": ["a"] * 4, "lang": ["en", "en", "es", "es"], "layer": [0, 1, 0, 1],
                       "top1": [.1, .9, .0, .0], "ci_low": [.03, .8, .0, .0]})
    t = onset_table(df, {"a": 1}, block_col="layer")
    assert t.lang.tolist() == ["en", "es"]
    assert t.onset_block.tolist()[0] == 0 and pd.isna(t.onset_block.iloc[1])
    assert t["block_at_0.5"].tolist()[0] == 1
