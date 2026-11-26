from pathlib import Path

import pytest

from src.outputs import adapter_meta, check_adapter_args, tagged


def test_no_tag_keeps_name():
    assert tagged("vlm_layers.csv", None) == "vlm_layers.csv"
    assert tagged(Path("a/vlm_meta.json"), None) == Path("a/vlm_meta.json")


def test_tag_goes_before_extension():
    assert tagged("vlm_layers.csv", "lm_seed0") == "vlm_layers_lm_seed0.csv"
    assert tagged("vlm_qwen25_vl_3b.npz", "vision-seed2") == "vlm_qwen25_vl_3b_vision-seed2.npz"


def test_folder_is_kept_and_type_preserved():
    assert tagged("nearest/vlm_conflict_examples.png", "t") == "nearest/vlm_conflict_examples_t.png"
    out = tagged(Path("/x/core/vlm_layers.png"), "t")
    assert isinstance(out, Path) and out == Path("/x/core/vlm_layers_t.png")


@pytest.mark.parametrize("bad", ["", "a/b", "a b", "../x", ".hidden", "a.b", "_x"])
def test_unsafe_tags_rejected(bad):
    with pytest.raises(ValueError):
        tagged("vlm_layers.csv", bad)


def test_adapter_needs_tag():
    with pytest.raises(ValueError, match="needs --tag"):
        check_adapter_args("some/adapter", None, loads_model=True)
    check_adapter_args("some/adapter", "lm_seed0", loads_model=True)
    check_adapter_args(None, None, loads_model=True)


def test_tag_without_adapter_only_without_model():
    with pytest.raises(ValueError, match="without --adapter"):
        check_adapter_args(None, "lm_seed0", loads_model=True)
    check_adapter_args(None, "lm_seed0", loads_model=False)


def test_adapter_meta_hashes_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"r": 16}')
    meta = adapter_meta(str(tmp_path))
    assert meta["path"] == str(tmp_path) and len(meta["config_sha256"]) == 64
    assert adapter_meta(None) is None
