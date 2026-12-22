import json

import numpy as np
import pandas as pd
import pytest

import scripts.textrate_summary as ts
from src.concepts import load_translations
from src.textrate import CLASSES, SCRAMBLED, TEST_FONTS, TEST_SIZES, TEST_LANGS

RU = load_translations("ru")


def write_run(d, train, rate, seed, en_hit_share, n_rows=None):
    """Synthetic run files: English hits on the first round(share*10) classes, other languages miss."""
    rid = f"resnet18-untrained-s{seed}" if train == "untrained" else f"resnet18-sup-r{rate:02d}-s{seed}"
    epochs = 0 if train == "untrained" else 60
    n_hit = round(en_hit_share * len(CLASSES))
    rows = []
    for lang in TEST_LANGS:
        for font in TEST_FONTS:
            for size in TEST_SIZES:
                for i, c in enumerate(CLASSES):
                    word = {"en": c, "ru": RU[c], "en_scr": SCRAMBLED[c]}[lang]
                    hit = int(lang == "en" and i < n_hit)
                    rows.append({"run_id": rid, "arch": "resnet18", "train": train,
                                 "rate": "" if train == "untrained" else rate, "seed": seed, "epochs": epochs,
                                 "lang": lang, "font": font.name, "font_seen": font.name.startswith("NotoSans"),
                                 "size": size, "word": word, "rank": 1 if hit else 2, "hit": hit,
                                 "head_pred": c, "head_hit": hit})
    df = pd.DataFrame(rows)
    if n_rows is not None:
        df = df.iloc[:n_rows]
    df.to_csv(d / f"{rid}.csv", index=False)
    (d / f"{rid}.json").write_text(json.dumps({"run_id": rid, "arch": "resnet18", "train": train,
                                               "rate": None if train == "untrained" else rate, "seed": seed,
                                               "epochs": epochs, "photo_acc": 0.1 if train == "untrained" else 0.9}))


def make_grid(d, share_by_rate):
    for s in ts.SEEDS:
        write_run(d, "untrained", None, s, 0.1)
        for r in ts.RATES:
            write_run(d, "sup", r, s, share_by_rate[r])


def test_gate_passes_on_rising_synthetic(tmp_path):
    make_grid(tmp_path, {0: 0.1, 5: 0.2, 20: 0.5, 50: 0.8})
    runs, _ = ts.load_runs(tmp_path)
    g = ts.gate(runs)
    assert g["pass"].all()
    assert g.iloc[-1]["condition"] == "gate"
    assert g.set_index("condition").loc["b_pooled_r50_minus_r00", "value"] == pytest.approx(0.7)


def test_gate_fails_on_flat_synthetic(tmp_path):
    make_grid(tmp_path, {0: 0.3, 5: 0.3, 20: 0.3, 50: 0.3})
    runs, _ = ts.load_runs(tmp_path)
    g = ts.gate(runs).set_index("condition")
    assert not g.loc["gate", "pass"]
    assert not g.loc["a_seed0_r50_minus_r00", "pass"]
    assert not g.loc["b_pooled_r50_minus_r00", "pass"]


def test_bootstrap_over_classes_not_images(tmp_path, monkeypatch):
    make_grid(tmp_path, {0: 0.1, 5: 0.2, 20: 0.5, 50: 0.8})
    runs, meta = ts.load_runs(tmp_path)
    sizes = []
    real = ts.bootstrap_ci
    monkeypatch.setattr(ts, "bootstrap_ci", lambda v, n, s: (sizes.append(len(v)), real(v, n, s))[1])
    ts.gate(runs)
    assert sizes == [10]
    sizes.clear()
    m = ts.metrics(runs, meta)
    whole = m["words"] == "all"
    assert set(np.array(sizes)[whole.to_numpy()]) == {10}
    assert set(m.loc[whole, "n_classes"]) == {10}


def test_incomplete_run_raises(tmp_path):
    make_grid(tmp_path, {0: 0.1, 5: 0.2, 20: 0.5, 50: 0.8})
    write_run(tmp_path, "sup", 20, 1, 0.5, n_rows=359)
    with pytest.raises(ValueError, match="359 rows"):
        ts.load_runs(tmp_path)


def test_missing_run_raises(tmp_path):
    make_grid(tmp_path, {0: 0.1, 5: 0.2, 20: 0.5, 50: 0.8})
    (tmp_path / "resnet18-sup-r50-s2.json").unlink()
    with pytest.raises(FileNotFoundError, match="r50-s2"):
        ts.load_runs(tmp_path)
