import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.compare import similarity
from src.config import ROOT
from src.crosslang import (CLEAN_PAIRS, COLUMNS, COGNATE, LANGS, LOOKALIKE_PAIRS, PAIRS, agreement_rows, best_layer,
                           lookalike_rows, normalize_reply, pair_rows, pair_rows_cross, plot_heatmap)
from src.vlm import layer_rows

COS = ("cos_same", "cos_diff", "cos_same_raw", "cos_diff_raw")
SCORES = ("n", "gap", "top1", "ci_low", "ci_high", "median_rank", "p")


def same_concepts(langs, n=20, d=32, noise=0.1, seed=0, layers=None):
    """One shared vector per concept; each language adds small noise and its own constant offset."""
    rng = np.random.default_rng(seed)
    shape = (n, d) if layers is None else (n, layers, d)
    base = rng.normal(size=shape)
    return {lang: base + noise * rng.normal(size=shape) + 3 * rng.normal(size=d) for lang in langs}


def by_direction(rows):
    return {(r["layer"], r["lang_a"], r["lang_b"]): r for r in rows}


def test_constants():
    assert LANGS == ("en", "es", "fr", "ru", "ar", "ja", "zh")
    assert len(PAIRS) == 21 and PAIRS[0] == ("en", "es") and all(p in PAIRS for p in LOOKALIKE_PAIRS)
    assert CLEAN_PAIRS == (("ru", "en"), ("ar", "en"), ("ja", "en"), ("zh", "en"))
    assert COLUMNS[5:9] == ("layer", "lang_a", "lang_b", "n") and COLUMNS[-1] == "p" and len(COLUMNS) == 19


def test_pair_rows_identical_languages():
    rows = pair_rows(same_concepts(("en", "es")))
    assert len(rows) == 2
    for r in rows:
        assert r["top1"] == 1.0 and r["median_rank"] == 1.0 and r["gap"] > 0.5 and r["p"] < 0.01
        assert r["cos_same"] > 0.9 and abs(r["cos_diff"]) < 0.2
        assert r["cos_same_raw"] > r["cos_diff_raw"] and r["cos_same_raw"] < r["cos_same"]  # offsets blur raw


def test_pair_rows_shuffled_is_chance():
    rng = np.random.default_rng(1)
    E = same_concepts(("en", "fr"), n=50, seed=1)
    E["fr"] = E["fr"][rng.permutation(50)]  # concept i of French is now another concept
    for r in pair_rows(E):
        assert r["top1"] <= 0.1 and r["p"] > 0.05 and abs(r["gap"]) < 0.1


def test_gap_equals_cos_same_minus_cos_diff():
    rows = pair_rows(same_concepts(("en", "ru", "zh"), noise=1.0, layers=3))
    assert len(rows) == 3 * 2 * 3
    for r in rows:
        assert r["cos_same"] - r["cos_diff"] == pytest.approx(r["gap"], abs=1e-12)


def test_directions_share_cosines():
    rows = by_direction(pair_rows(same_concepts(("es", "ja"), noise=2.0, layers=2)))
    for layer in (0, 1):
        ab, ba = rows[layer, "es", "ja"], rows[layer, "ja", "es"]
        assert all(ab[k] == pytest.approx(ba[k]) for k in COS)
        assert ab["n"] == ba["n"] == 20


def test_two_d_equals_three_d():
    E2 = same_concepts(("en", "ar", "ja"), noise=1.5)
    rows2 = pair_rows(E2, against=E2["en"] + 1)
    rows3 = pair_rows({k: v[:, None, :] for k, v in E2.items()}, against=(E2["en"] + 1)[:, None, :])
    assert len(rows2) == len(rows3) == 3 * 2 + 3
    for r2, r3 in zip(rows2, rows3):
        assert r2["layer"] is None and r3["layer"] == 0
        assert {k: v for k, v in r2.items() if k != "layer"} == {k: v for k, v in r3.items() if k != "layer"}


def test_row_count_seven_languages():
    rows = pair_rows(same_concepts(LANGS, n=12, d=8, layers=2))
    assert len(rows) == 84
    for layer in (0, 1):
        sub = [r for r in rows if r["layer"] == layer]
        assert len(sub) == 42 and len({(r["lang_a"], r["lang_b"]) for r in sub}) == 42
        assert len({frozenset((r["lang_a"], r["lang_b"])) for r in sub}) == 21
    assert list(rows[0]) == list(COLUMNS[5:])  # keys in COLUMNS order from layer on
    assert set(pd.DataFrame(rows, columns=COLUMNS).columns) == set(COLUMNS)


def test_nan_layer_stays_nan():
    E = same_concepts(("en", "es", "zh"), layers=2)
    const = np.random.default_rng(3).normal(size=32)
    for lang in E:
        E[lang][:, 0] = const  # layer 0: every concept has the same vector (the last template token)
    rows = pair_rows(E)
    for r in rows:
        if r["layer"] == 0:
            assert np.isnan(r["top1"]) and np.isnan(r["p"]) and np.isnan(r["gap"])
            assert np.isnan(r["cos_same"]) and np.isnan(r["cos_diff"])
            assert r["cos_same_raw"] == pytest.approx(1.0) and r["cos_diff_raw"] == pytest.approx(1.0)
        else:
            assert r["top1"] == 1.0 and np.isfinite(r["cos_same"])


def test_against_rows():
    E = same_concepts(LANGS, n=12, d=8)
    photo = np.random.default_rng(5).normal(size=(12, 8))
    rows = pair_rows(E, against=photo)
    assert len(rows) == 42 + 7
    extra = [r for r in rows if r["lang_b"] == "photo"]
    assert rows[42:] == extra and [r["lang_a"] for r in extra] == list(LANGS)
    assert not any(r["lang_a"] == "photo" for r in rows)
    expected = layer_rows(E["ru"][:, None, :], photo[:, None, :])[0]
    got = next(r for r in extra if r["lang_a"] == "ru")
    assert all(got[k] == expected[k] for k in SCORES)
    with pytest.raises(ValueError):
        pair_rows({**E, "photo": photo})


def test_pair_rows_cross_matches_layer_rows():
    Q = same_concepts(("en", "fr", "zh"), noise=1.0, layers=2, seed=7)
    C = {k: v + 0.5 * np.random.default_rng(8).normal(size=v.shape) for k, v in Q.items()}
    rows = pair_rows_cross(Q, C)
    assert len(rows) == 3 * 2 * 2
    for r in rows:
        q, c = Q[r["lang_a"]], C[r["lang_b"]]
        expected = layer_rows(q, c)[r["layer"]]
        assert all(r[k] == expected[k] for k in SCORES)
        S = similarity(q[:, r["layer"]], c[:, r["layer"]])
        assert r["cos_same"] == pytest.approx(np.diag(S).mean())
        assert r["cos_same"] - r["cos_diff"] == pytest.approx(r["gap"], abs=1e-12)
    rows = by_direction(rows)
    assert rows[0, "en", "fr"]["cos_same"] != rows[0, "fr", "en"]["cos_same"]  # cosines per direction
    assert len(pair_rows_cross(Q, {"en": C["en"]})) == 2 * 2  # fr -> en and zh -> en only


def test_lookalike_groups():
    n = 6  # hand-made words, not real translations
    words = {"en": ["dog", "cow", "piano", "moon", "tree", "bread"],
             "es": ["perro", "chien", "piano", "luna", "árbol", "pan"],
             "fr": ["chien", "chien", "piano", "lune", "arbre", "pain"],
             "ja": ["犬", "猫", "林檎", "レモン", "ピアノ", "虎"],
             "zh": ["犬", "猫", "苹果", "柠檬", "钢琴", "虎"]}
    rng = np.random.default_rng(0)
    E = {lang: rng.normal(size=(n, 16)) for lang in words}
    E["fr"][1:] = E["es"][1:] + 0.01 * rng.normal(size=(5, 16))  # look-alike words also match
    E["zh"][[0, 1, 5]] = E["ja"][[0, 1, 5]] + 0.01 * rng.normal(size=(3, 16))
    rows = lookalike_rows(E, words)
    assert len(rows) == 4 * 2 and "layer" not in rows[0]
    got = {(r["lang_a"], r["lang_b"], r["group"]): r for r in rows}
    assert got["en", "es", "look-alike"]["n"] == 1 and got["en", "es", "not"]["n"] == 5  # piano; dog/perro is not
    assert got["en", "fr", "look-alike"]["n"] == 1
    es_fr = got["es", "fr", "look-alike"]
    assert es_fr["n"] == 5 and got["es", "fr", "not"]["n"] == 1  # chien/chien, piano, luna/lune, ...; perro/chien not
    assert es_fr["top1_ab"] == 1.0 and es_fr["top1_ba"] == 1.0  # rank 1 among all 6, not among the 5
    ja_zh = got["ja", "zh", "look-alike"]
    assert ja_zh["n"] == 3  # 犬/犬, 猫/猫, 虎/虎
    assert ja_zh["top1_ab"] == 1.0 and ja_zh["top1_ba"] == 1.0
    assert ja_zh["cos_same"] > got["ja", "zh", "not"]["cos_same"]
    assert np.isnan(lookalike_rows({"en": E["en"], "es": E["es"]}, {"en": ["a"] * n, "es": ["b"] * n})[0]["top1_ab"])
    rows3 = lookalike_rows({k: v[:, None, :] for k, v in E.items()}, words)
    assert [r.pop("layer") for r in rows3] == [0] * 8
    assert rows3 == rows


def test_cognate_matches_run_core():
    from scripts.run_core import COGNATE as RUN_CORE_COGNATE

    assert COGNATE == RUN_CORE_COGNATE


def test_agreement_identical_and_deranged():
    n = 20
    en = [f"word{i}" for i in range(n)]
    outputs = {"en": en, "es": list(en), "fr": en[1:] + en[:1]}  # es copies en; fr is shifted by one concept
    correct = {"en": np.ones(n, bool), "es": np.arange(n) < 10, "fr": np.zeros(n, bool)}
    rows = {(r["lang_a"], r["lang_b"]): r for r in agreement_rows(outputs, correct, n_perm=500)}
    assert list(rows) == [("en", "es"), ("en", "fr"), ("es", "fr")]
    same = rows["en", "es"]
    assert same["same"] == 1.0 and same["ci_low"] == same["ci_high"] == 1.0 and same["p"] == pytest.approx(1 / 501)
    assert 0.02 < same["chance_same"] < 0.1  # one fixed point per shuffle on average: 1/20
    assert same["both_correct"] == 0.5 and same["n"] == n
    shifted = rows["en", "fr"]
    assert shifted["same"] == 0.0 and shifted["p"] == 1.0 and shifted["both_correct"] == 0.0
    assert rows == {(r["lang_a"], r["lang_b"]): r for r in agreement_rows(outputs, correct, n_perm=500)}
    assert np.isnan(agreement_rows(outputs, None, n_perm=10)[0]["both_correct"])
    with pytest.raises(ValueError):
        agreement_rows({"en": en, "es": en[:-1]}, None)


def test_agreement_empty_output_never_agrees():
    en = ["dog", "", "cat", None, "fox", float("nan")]
    es = ["dog", "", "cat", None, "owl", float("nan")]  # empty on both sides at 1, 3 and 5: no answer (ADR-XL13)
    row = agreement_rows({"en": en, "es": es}, None, n_perm=200)[0]
    assert row["n"] == 6 and row["same"] == pytest.approx(2 / 6)
    filled = agreement_rows({"en": ["dog", "x", "cat", "y", "fox", "z"], "es": ["dog", "u", "cat", "v", "owl", "w"]},
                            None, n_perm=200)[0]
    row.pop("both_correct"), filled.pop("both_correct")  # NaN without `correct`
    assert row == filled  # empty outputs act as answers that match nothing, in the shuffles too
    labels = agreement_rows({"en": [0, 1, 2, 3], "es": [0, 1, 2, 0]}, None, n_perm=50)[0]
    assert labels["same"] == 0.75  # integer label 0 is an answer, not empty


def test_normalize_reply():
    assert normalize_reply("The dog.") == "dog"
    assert normalize_reply(" An Acorn ") == "acorn"
    assert normalize_reply("狗。") == "狗"
    assert normalize_reply("a hot-dog!") == "hotdog"
    assert normalize_reply("Theater") == "theater"
    assert normalize_reply("") == ""


def test_best_layer_earliest_tie():
    rows = []
    for layer, top1 in enumerate([np.nan, 0.4, 0.6, 0.2, 0.6]):
        for a, b in (("en", "es"), ("es", "en")):
            rows.append({"route": "pixels", "readout": "last", "layer": layer, "lang_a": a, "lang_b": b, "top1": top1})
            rows.append({"route": "text", "readout": "last", "layer": layer, "lang_a": a, "lang_b": b, "top1": 0.9})
        rows.append({"route": "pixels", "readout": "last", "layer": layer, "lang_a": "en", "lang_b": "photo",
                     "top1": 1.0 if layer == 3 else 0.0})
    rows.append({"route": "pixels", "readout": "last", "layer": None, "lang_a": "en", "lang_b": "es", "top1": 1.0})
    df = pd.DataFrame(rows)
    assert best_layer(df) == 2  # 2 and 4 tie; other routes, photo rows and layer-less rows are ignored
    df.loc[(df.layer == 2) & (df.lang_a == "es") & (df.route == "pixels"), "top1"] = np.nan
    assert best_layer(df) == 4  # a layer with a NaN row has no mean


def test_plot_heatmap_writes_file(tmp_path):
    E = same_concepts(LANGS, n=12, d=8, noise=1.0)
    df = pd.DataFrame(pair_rows(E, against=E["en"]))
    out = tmp_path / "crosslang" / "heatmap.png"
    plot_heatmap(df, "synthetic: word images, final layer", out)
    assert out.exists() and out.stat().st_size > 10_000
    with pytest.raises(ValueError):
        plot_heatmap(pd.concat([df, df]), "two layers", tmp_path / "bad.png")


def test_import_does_not_load_torch():
    code = "import sys, src.crosslang; assert 'torch' not in sys.modules and 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
