import math

import pandas as pd
import pytest

from scripts.run_ft_benchmarks import COLUMNS, model_seed, parse_args, rows_mmstar, rows_mtvqa, upsert


def test_adapter_and_tag_go_together():
    with pytest.raises(SystemExit):
        parse_args(["--benchmark", "MMStar", "--adapter", "x"])
    with pytest.raises(SystemExit):
        parse_args(["--benchmark", "MMStar", "--tag", "lm_seed0"])
    a = parse_args(["--benchmark", "MTVQA_TEST", "--adapter", "x", "--tag", "vision_seed2"])
    assert a.tag == "vision_seed2"
    assert parse_args(["--benchmark", "MMStar"]).adapter is None


def test_bad_benchmark_and_tag_refused():
    with pytest.raises(SystemExit):
        parse_args(["--benchmark", "MMBench"])
    with pytest.raises(SystemExit):
        parse_args(["--benchmark", "MMStar", "--adapter", "x", "--tag", "lm-seed0"])


def test_model_seed():
    assert model_seed("lm_seed1") == ("lm", 1.0)
    m, s = model_seed(None)
    assert m == "base" and math.isnan(s)


def test_rows_mtvqa_shape():
    rows = rows_mtvqa({"RU": 30.0, "KR": 10.0, "Average": 25.0}, {"RU": 756, "KR": 558, "Average": 6778}, "lm", 0.0)
    d = pd.DataFrame(rows)
    assert list(d.columns) == COLUMNS
    assert set(d.lang) == {"ru", "ko", "all"} and d.loc[d.lang == "all", "n"].item() == 6778


def test_rows_mmstar_shape():
    acc = pd.DataFrame({"split": ["none"], "Overall": [0.559], "math": [0.5], "science & technology": [0.4]})
    d = pd.DataFrame(rows_mmstar(acc, 1500, "base", float("nan")))
    assert list(d.columns) == COLUMNS
    assert d.loc[d.lang == "en", "score"].item() == pytest.approx(55.9)
    assert set(d.lang) == {"en", "en:math", "en:science & technology"}


def test_upsert_replaces_same_model_and_seed(tmp_path):
    p = tmp_path / "ft_benchmarks.csv"
    upsert(p, rows_mtvqa({"RU": 1.0}, {"RU": 1}, "base", float("nan")))
    upsert(p, rows_mtvqa({"RU": 2.0}, {"RU": 1}, "lm", 0.0))
    d = upsert(p, rows_mtvqa({"RU": 3.0}, {"RU": 1}, "base", float("nan")))
    assert len(d) == 2
    assert d.loc[d.model == "base", "score"].item() == 3.0
    assert d.loc[d.model == "lm", "score"].item() == 2.0
