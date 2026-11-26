import numpy as np
import pytest

from src.vlm import blank_images, layer_rows, token_ranks


def test_blank_images_are_white():
    b = blank_images(2)
    assert b.shape == (2, 224, 224, 3) and b.dtype == np.uint8 and b.min() == 255


def test_token_ranks_takes_best_of_the_given_ids():
    logits = np.array([[0.1, 0.9, 0.5, 0.3], [2.0, 1.0, 0.0, -1.0]])
    assert token_ranks(logits, [[2], [3]]).tolist() == [2, 4]
    assert token_ranks(logits, [[3, 1], [1, 2]]).tolist() == [1, 2]
    with pytest.raises(ValueError):
        token_ranks(logits, [[0]])
    with pytest.raises(ValueError):
        token_ranks(logits, [[0], []])


def test_layer_rows_finds_the_layer_where_two_routes_meet():
    rng = np.random.default_rng(0)
    n, d = 20, 32
    shared = rng.normal(size=(n, d))
    Q = np.stack([rng.normal(size=(n, d)), shared + 0.1 * rng.normal(size=(n, d)) + 5], axis=1)
    C = np.stack([rng.normal(size=(n, d)), shared + 0.1 * rng.normal(size=(n, d)) - 5], axis=1)
    rows = layer_rows(Q, C, n_perm=500)
    assert [r["layer"] for r in rows] == [0, 1]
    assert rows[0]["top1"] < 0.3 and rows[0]["p"] > 0.01
    assert rows[1]["top1"] == 1.0 and rows[1]["median_rank"] == 1.0 and rows[1]["p"] < 0.01
    assert rows[0]["ci_low"] <= rows[0]["top1"] <= rows[0]["ci_high"]
    assert rows[1]["ci_low"] == rows[1]["ci_high"] == 1.0
    with pytest.raises(ValueError):
        layer_rows(Q, C[:, :1])


def test_layer_rows_gives_nan_when_a_set_is_constant():
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(10, 1, 8))
    C = np.tile(rng.normal(size=(1, 1, 8)), (10, 1, 1))  # every concept has the same vector
    row = layer_rows(Q, C, n_perm=50)[0]
    assert np.isnan(row["top1"]) and np.isnan(row["median_rank"]) and np.isnan(row["p"])
    assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])


# Q10: VLM(adapter=...) merges a Q07 adapter before the hooks are registered.

def _tiny_vlm_parts():
    from tests.test_ft_train import tiny_inputs, tiny_model

    x = {k: v for k, v in tiny_inputs().items() if k != "labels"}
    return tiny_model, x


def _saved_adapter(tmp_path, target, trained):
    import torch

    from src.ft_train import apply_lora, save_adapter

    tiny_model, _ = _tiny_vlm_parts()
    model = apply_lora(tiny_model(), target)
    if trained:
        with torch.no_grad():
            for _, p in model.named_parameters():
                if p.requires_grad:
                    p.add_(0.05 * torch.randn_like(p))
    save_adapter(model, target, tmp_path / target)
    return tmp_path / target


def _hooked_vlm(model):
    from src.vlm import VLM

    vlm = VLM.__new__(VLM)
    vlm._attach(model)
    return vlm


@pytest.mark.parametrize("target", ["lm", "vision"])
def test_untrained_adapter_merges_to_same_logits(tmp_path, target):
    import torch

    from src.vlm import adapter_target, merge_adapter

    tiny_model, x = _tiny_vlm_parts()
    path = _saved_adapter(tmp_path, target, trained=False)
    assert adapter_target(path) == target
    merged = merge_adapter(tiny_model(), path)
    with torch.no_grad():
        assert torch.allclose(tiny_model()(**x).logits, merged(**x).logits, atol=1e-6)


@pytest.mark.parametrize("target", ["lm", "vision"])
def test_trained_adapter_changes_logits_and_matches_peft(tmp_path, target):
    import torch

    from src.ft_train import load_adapter
    from src.vlm import merge_adapter

    tiny_model, x = _tiny_vlm_parts()
    path = _saved_adapter(tmp_path, target, trained=True)
    merged = merge_adapter(tiny_model(), path)
    with torch.no_grad():
        got = merged(**x).logits
        assert not torch.allclose(tiny_model()(**x).logits, got, atol=1e-5)
        want = load_adapter(tiny_model(), target, path)(**x).logits   # unmerged PEFT model, same weights
    assert torch.allclose(want, got, atol=1e-5)


def test_hooks_on_merged_model_sit_on_plain_layers(tmp_path):
    import torch

    from src.ft_train import load_adapter
    from src.vlm import merge_adapter

    tiny_model, x = _tiny_vlm_parts()
    path = _saved_adapter(tmp_path, "lm", trained=True)
    vlm = _hooked_vlm(merge_adapter(tiny_model(), path))
    assert vlm.n_layers == 3                                     # 2-layer LM: input of layer 0 + 2 outputs
    assert {type(b).__name__ for b in vlm._lm.layers} == {"Qwen2_5_VLDecoderLayer"}
    assert not any("lora_" in n for n, _ in vlm.model.named_modules())
    with torch.no_grad():
        vlm.model(**x)
    assert len(vlm._captured) == 3
    # negative case: hooking the unmerged PEFT model would put LoRA-wrapped projections inside the layers
    unmerged = load_adapter(tiny_model(), "lm", path)
    assert any("lora_" in n for n, _ in unmerged.get_base_model().model.language_model.layers.named_modules())


def test_adapter_target_rejects_unknown_modules(tmp_path):
    import json

    from src.vlm import adapter_target

    (tmp_path / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj"]}))
    with pytest.raises(ValueError, match="neither Q07 target"):
        adapter_target(tmp_path)
