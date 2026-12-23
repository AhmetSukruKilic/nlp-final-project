import json

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import textrate_train as tt
from src.textrate import CLASSES

N_PER_CLASS = 4


def _write_npz(path, n_per_class=N_PER_CLASS, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(CLASSES)), n_per_class).astype(np.int64)
    images = rng.integers(0, 256, size=(len(labels), 256, 256, 3), dtype=np.uint8)
    np.savez(path, images=images, labels=labels, src_file=np.array(["x"] * len(labels)),
             src_row=np.arange(len(labels)))


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    _write_npz(d / "train.npz", seed=1)
    _write_npz(d / "val.npz", seed=2)
    return d


def _args(data, tmp_path, *extra):
    return tt.parse_args(["--data", str(data), "--workers", "0", "--batch-size", "8", "--device", "cpu",
                          "--ckpt-dir", str(tmp_path / "ckpt"), "--out", str(tmp_path / "runs"), *extra])


def test_untrained_run_writes_csv_and_json(data, tmp_path):
    assert tt.run(_args(data, tmp_path, "--epochs", "0", "--seed", "0")) == "done"
    d = pd.read_csv(tmp_path / "runs" / "resnet18-untrained-s0.csv")
    m = json.loads((tmp_path / "runs" / "resnet18-untrained-s0.json").read_text())
    assert len(d) == 360
    assert list(d.columns) == tt.CSV_COLUMNS
    assert set(d.lang) == {"en", "ru", "en_scr"}
    assert d.groupby("lang").size().to_dict() == {"en": 120, "ru": 120, "en_scr": 120}
    assert set(d["rank"]) <= set(range(1, 11)) and (d.hit == (d["rank"] == 1)).all()
    assert set(m) == {"run_id", "arch", "train", "rate", "seed", "epochs", "photo_acc", "train_seconds", "device",
                      "git_sha", "n_train", "n_text_photos", "finished_utc"}
    assert m["n_train"] == 0 and m["epochs"] == 0 and m["train"] == "untrained"
    # finished run is skipped on rerun
    assert tt.run(_args(data, tmp_path, "--epochs", "0", "--seed", "0")) == "skipped"


def test_run_id_format():
    assert tt.run_id_for("resnet18", "sup", 50, 0, 60) == "resnet18-sup-r50-s0"
    assert tt.run_id_for("resnet18", "sup", 5, 2, 60) == "resnet18-sup-r05-s2"
    assert tt.run_id_for("resnet18", "sup", 0, 1, 60) == "resnet18-sup-r00-s1"
    assert tt.run_id_for("resnet18", "sup", 20, 1, 0) == "resnet18-untrained-s1"


def test_random_init_differs_by_seed(monkeypatch):
    def no_download(*a, **k):
        raise AssertionError("pretrained weights requested")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", no_download)
    m0, _ = tt.build_resnet18(0)
    m0b, _ = tt.build_resnet18(0)
    m1, f1 = tt.build_resnet18(1)
    assert torch.equal(m0.conv1.weight, m0b.conv1.weight)
    assert not torch.equal(m0.conv1.weight, m1.conv1.weight)
    assert m1.fc.out_features == len(CLASSES)
    assert f1(torch.zeros(2, 3, 224, 224)).shape == (2, 512)


def _final_state(tmp_path, name):
    return torch.load(tmp_path / name / "resnet18-sup-r50-s0.pt", weights_only=False)["model"]


def test_resume_matches_uninterrupted(data, tmp_path):
    common = ("--rate", "50", "--seed", "0", "--epochs", "2")
    a = _args(data, tmp_path, *common)
    a.ckpt_dir, a.out = tmp_path / "ck_a", tmp_path / "out_a"
    assert tt.run(a) == "done"

    b = _args(data, tmp_path, *common)
    b.ckpt_dir, b.out = tmp_path / "ck_b", tmp_path / "out_b"
    assert tt.run(b, stop_after=1) == "stopped"
    assert torch.load(b.ckpt_dir / "resnet18-sup-r50-s0.pt", weights_only=False)["epoch"] == 1
    assert not (b.out / "resnet18-sup-r50-s0.json").exists()
    assert tt.run(b) == "done"

    sa, sb = _final_state(tmp_path, "ck_a"), _final_state(tmp_path, "ck_b")
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    ra = pd.read_csv(a.out / "resnet18-sup-r50-s0.csv")
    rb = pd.read_csv(b.out / "resnet18-sup-r50-s0.csv")
    pd.testing.assert_frame_equal(ra, rb)
    m = json.loads((a.out / "resnet18-sup-r50-s0.json").read_text())
    assert m["n_train"] == 40 and m["n_text_photos"] == 20  # round(50% of 4) = 2 per class


_GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(_GPU is None, reason="needs a cuda or mps device")
def test_rng_state_restores_after_load_to_gpu():
    # Resume loads the checkpoint with map_location=device, which moves the saved rng ByteTensors to the GPU.
    torch.manual_seed(123)
    state = tt._rng_state()
    expected = torch.rand(3)
    state["torch"] = state["torch"].to(_GPU)
    if "cuda" in state:
        state["cuda"] = [t.to(_GPU) for t in state["cuda"]]
    tt._set_rng_state(state)
    assert torch.equal(torch.rand(3), expected)


def test_val_never_in_training(data, tmp_path, monkeypatch):
    seen = {}

    def fake_trainer(model, ds, **kw):
        seen["ds"] = ds
        return False  # "stopped": skips the evaluation, not needed here

    monkeypatch.setitem(tt.TRAINERS, "sup", fake_trainer)
    assert tt.run(_args(data, tmp_path, "--rate", "20", "--epochs", "1", "--max-per-class", "3")) == "stopped"
    ds = seen["ds"]
    with np.load(data / "train.npz") as z:
        train_imgs, train_labels = z["images"], z["labels"]
    keep = np.concatenate([np.flatnonzero(train_labels == c)[:3] for c in range(len(CLASSES))])
    assert len(ds) == len(keep) == 30
    assert np.array_equal(ds.images, train_imgs[np.sort(keep)])
    with np.load(data / "val.npz") as z:
        val_imgs = z["images"]
    for v in val_imgs:
        assert not (ds.images == v).all(axis=(1, 2, 3)).any()


def test_dataset_paste_only_in_subset():
    images = np.full((2, 256, 256, 3), 128, dtype=np.uint8)
    ds = tt.TextRateTrain(images, np.array([0, 1]), np.array([True, False]), seed=0)
    x0, y0 = ds[0]
    x1, y1 = ds[1]
    assert x0.shape == (3, 224, 224) and (y0, y1) == (0, 1)
    assert x0.std(dim=(1, 2)).max() > 0.1  # word drawn on a flat grey photo
    assert x1.std(dim=(1, 2)).max() < 1e-6  # flat photo, no text
    assert torch.equal(ds[0][0], x0)  # same (seed, epoch, index) -> same sample
    ds.set_epoch(1)
    assert not torch.equal(ds[0][0], x0)


def _encode(label):
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    img[0, 0, 0] = 20 * label
    return img


def test_rank_hits_perfect_features(monkeypatch):
    def fake_word_images(lang):
        rows, imgs = [], []
        for font in ("a", "b", "c", "d"):
            for size in (32, 52, 72):
                for label, w in enumerate(CLASSES):
                    imgs.append(_encode(label))
                    rows.append({"lang": lang, "font": font, "font_seen": font in "ab", "size": size, "word": w,
                                 "label": label})
        return np.stack(imgs), pd.DataFrame(rows)

    def one_hot(x):
        pix = x[:, 0, 0, 0] * float(tt.STD[0]) + float(tt.MEAN[0])
        label = torch.round(pix * 255 / 20).long()
        return torch.nn.functional.one_hot(label, len(CLASSES)).float()

    monkeypatch.setattr(tt, "word_images", fake_word_images)
    labels = np.repeat(np.arange(len(CLASSES)), 3)
    val = np.stack([np.pad(_encode(c), ((16, 16), (16, 16), (0, 0))) for c in labels])  # 256, crop gives 224
    model, _ = tt.build_resnet18(0)
    rows, acc = tt.evaluate(model, one_hot, (val, labels), "cpu")
    assert len(rows) == 360
    assert (rows["rank"] == 1).all() and (rows.hit == 1).all()
    assert 0.0 <= acc <= 1.0
