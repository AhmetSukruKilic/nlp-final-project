"""C12 Qwen bridge: directions, untested classes, row tags and the LM stage, on synthetic arrays (no model)."""

import numpy as np
import pandas as pd

from scripts.generate import fit_bridge
from scripts.run_crosslang_embed import LOOKALIKE_COLUMNS
from scripts.run_crosslang_qwen_pictures import (c04_gap, lm_and_bridge, photo_direction, score, untested_classes,
                                                 word_directions)
from src.crosslang import COLUMNS, LANGS, pair_rows

N, D = 12, 16


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    concept = rng.normal(size=(N, D))
    words = {lang: (concept + rng.normal(scale=0.5, size=(N, D)) + rng.normal(size=D)).astype(np.float32)
             for lang in LANGS}
    photo = (concept + rng.normal(scale=0.5, size=(N, D))).astype(np.float32)
    bridge = fit_bridge(rng.normal(size=(200, D)), rng.normal(size=(200, 8)))
    names = {lang: [f"{lang}{i}" for i in range(N)] for lang in LANGS}
    return words, photo, bridge, names


def test_word_directions_zero_mean_per_language():
    words, *_ = synthetic()
    E = word_directions(words)
    for lang in LANGS:
        assert np.abs(E[lang].mean(axis=0)).max() < 1e-5
        assert np.allclose(E[lang], words[lang] - words[lang].mean(axis=0))


def test_photo_direction_subtracts_mx():
    _, photo, bridge, _ = synthetic()
    assert np.allclose(photo_direction(photo, bridge), photo - bridge["mx"])
    _, P = lm_and_bridge(*synthetic()[:3])["directions"]
    assert np.allclose(P, photo - bridge["mx"])


def test_untested_excludes_tested():
    tested = np.random.default_rng(1).choice(1000, size=50, replace=False)
    untested = untested_classes(tested)
    assert len(untested) == 1000 - 50
    assert not set(untested) & set(tested.tolist())
    assert untested == sorted(untested)


def test_row_tags():
    words, photo, bridge, names = synthetic()
    stages = lm_and_bridge(words, photo, bridge)
    stages.pop("directions")
    df, like = score(stages, names)
    assert list(df.columns) == list(COLUMNS) and list(like.columns) == list(LOOKALIKE_COLUMNS)
    assert len(df) == 2 * (42 + 7)
    assert list(df.stage.unique()) == ["LM", "bridge"]
    for d in (df, like):
        assert set(d.output) == {"picture"} and set(d.model) == {"qwen25_vl_3b"}
        assert set(d.route) == {"pixels"} and set(d.readout) == {"last"}
        assert list(d.layer.unique()) == [36]
    assert (df.lang_b == "photo").sum() == 2 * 7
    assert stages["bridge"][1].shape == (N, 8)


def test_lm_stage_equals_pair_rows():
    words, photo, bridge, names = synthetic()
    stages = lm_and_bridge(words, photo, bridge)
    df, _ = score({"LM": stages["LM"]}, names)
    direct = pd.DataFrame(pair_rows(words, against=photo))
    cols = [c for c in direct.columns if c != "layer"]
    pd.testing.assert_frame_equal(df[cols].reset_index(drop=True), direct[cols], check_dtype=False)


def test_c04_gap():
    words, photo, bridge, names = synthetic()
    df, _ = score({"LM": lm_and_bridge(words, photo, bridge)["LM"]}, names)
    c04 = df.assign(output="embedding", layer=36)
    assert c04_gap(df, c04) == (42, 0.0)
    c04.loc[0, "top1"] += 0.1
    assert abs(c04_gap(df, c04)[1] - 0.1) < 1e-12
