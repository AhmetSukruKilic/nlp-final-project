"""merge_rows: a run that scores only some outputs keeps the rows of the others (C03, C07)."""

import pandas as pd
import pytest

from scripts.run_crosslang_embed import LOOKALIKE_COLUMNS, merge_rows
from src.crosslang import COLUMNS


def rows(model, stage, top1, layers=(None,), readout=""):
    out = []
    for layer in layers:
        r = dict.fromkeys(COLUMNS, 0.5)
        r.update(output="embedding", model=model, route="pixels", readout=readout, stage=stage, layer=layer,
                 lang_a="en", lang_b="es", n=50, top1=top1)
        out.append(r)
    df = pd.DataFrame(out, columns=COLUMNS)
    df["layer"] = df["layer"].astype("Int64")
    return df


def test_missing_file_returns_new(tmp_path):
    new = rows("dinov3_h", "final", 0.5)
    assert merge_rows(tmp_path / "x.csv", new, COLUMNS).equals(new)


def test_keeps_outputs_not_scored_and_replaces_scored(tmp_path):
    path = tmp_path / "x.csv"
    old = pd.concat([rows("dinov3_h", "final", 0.5), rows("qwen", "LM", 0.3, layers=(0, 36), readout="last"),
                     rows("clip_b16", "final", 0.4)], ignore_index=True)
    old.to_csv(path, index=False, float_format="%.8f")
    merged = merge_rows(path, rows("qwen", "LM", 0.9, layers=(0, 36), readout="last"), COLUMNS)
    assert list(merged.model) == ["dinov3_h", "qwen", "qwen", "clip_b16"]  # rescored output keeps its place
    assert list(merged.top1) == [0.5, 0.9, 0.9, 0.4]
    assert list(merged.layer.astype(object)) == [pd.NA, 0, 36, pd.NA]
    assert list(merged.readout) == ["", "last", "last", ""]


def test_new_output_goes_last_and_round_trips(tmp_path):
    path = tmp_path / "x.csv"
    rows("dinov3_h", "final", 0.5).to_csv(path, index=False, float_format="%.8f")
    merged = merge_rows(path, rows("qwen", "S0", 0.2), COLUMNS)
    assert list(merged.stage) == ["final", "S0"]
    merged.to_csv(tmp_path / "y.csv", index=False, float_format="%.8f")
    again = merge_rows(tmp_path / "y.csv", rows("qwen", "S0", 0.2), COLUMNS)
    again.to_csv(tmp_path / "z.csv", index=False, float_format="%.8f")
    assert (tmp_path / "y.csv").read_text() == (tmp_path / "z.csv").read_text()


def test_column_mismatch_raises(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="move it away"):
        merge_rows(path, rows("dinov3_h", "final", 0.5), COLUMNS)


def test_lookalike_columns(tmp_path):
    path = tmp_path / "x.csv"
    base = dict(output="embedding", model="m", route="pixels", readout="", layer=None, lang_a="en", lang_b="es",
                group="not", n=37, top1_ab=0.3, top1_ba=0.2, cos_same=0.1)
    pd.DataFrame([{**base, "stage": "final"}, {**base, "stage": "S0"}], columns=LOOKALIKE_COLUMNS).to_csv(path, index=False)
    new = pd.DataFrame([{**base, "stage": "S0", "top1_ab": 0.9}], columns=LOOKALIKE_COLUMNS)
    merged = merge_rows(path, new, LOOKALIKE_COLUMNS)
    assert list(merged.stage) == ["final", "S0"] and list(merged.top1_ab) == [0.3, 0.9]


def test_picture_todo_draws_the_dino_directions():
    import numpy as np

    from scripts.run_crosslang_pictures import CONDS, picture_todo
    from src.crosslang import LANGS

    rng = np.random.default_rng(0)
    E = {lang: rng.normal(size=(4, 3)) for lang in LANGS}
    photo = rng.normal(size=(4, 3))
    words = ["a", "b", "c", "d"]
    todo = picture_todo((E, photo), words, CONDS, 4)
    assert [t[0] for t in todo[::4]] == list(CONDS) and len(todo) == 4 * len(CONDS)
    assert todo[1][:2] == ("photo", "b") and np.array_equal(todo[1][2], photo[1])
    zh = [t for t in todo if t[0] == "zh"]
    assert [t[1] for t in zh] == words and np.array_equal(np.stack([t[2] for t in zh]), E["zh"])
    assert len(picture_todo((E, photo), words, ("photo", "en"), 3)) == 6
