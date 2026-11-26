import re

import pytest
import torch

from src.ft_train import LM_REGEX, VISION_REGEX, apply_lora, load_adapter, lr_lambda, save_adapter, trainable_names


def tiny_model(seed=0):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    cfg = Qwen2_5_VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=48,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=56,
                           fullatt_block_indexes=[1], in_channels=3),
        text_config=dict(hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=1000, max_position_embeddings=512,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 2, 2]}, rope_theta=10000.0),
        image_token_id=990, video_token_id=991, vision_start_token_id=992)
    torch.manual_seed(seed)
    return Qwen2_5_VLForConditionalGeneration(cfg).eval()


def tiny_inputs():
    """One 28x28 image (2x2 patches -> 1 merged token) inside a short text."""
    g = torch.Generator().manual_seed(0)
    ids = torch.tensor([[5, 992, 990, 7, 8, 9]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "pixel_values": torch.randn(4, 3 * 2 * 14 * 14, generator=g),
            "image_grid_thw": torch.tensor([[1, 2, 2]]), "labels": ids.clone()}


def test_lm_target_trains_only_language_model_lora():
    names = trainable_names(apply_lora(tiny_model(), "lm"))
    assert names and all("lora_" in n and "language_model" in n for n in names)
    assert not any("visual" in n for n in names)
    # every LM projection got an adapter: 2 layers x 7 projections x (A, B)
    assert len(names) == 2 * 7 * 2


def test_vision_target_trains_vit_lora_and_full_merger():
    names = trainable_names(apply_lora(tiny_model(), "vision"))
    assert not any("language_model" in n for n in names)
    lora = [n for n in names if "lora_" in n]
    merger = [n for n in names if "visual.merger" in n]
    assert len(lora) == 2 * 5 * 2 and all("visual.blocks" in n for n in lora)
    assert merger and all("lora_" not in n for n in merger)


def test_bare_names_would_select_both_sides():
    # why the regex: gate_proj/up_proj/down_proj exist in the ViT and in the LM
    names = [n for n, _ in tiny_model().named_modules() if n.endswith("gate_proj")]
    assert any("visual" in n for n in names) and any("language_model" in n for n in names)
    assert not any(re.fullmatch(LM_REGEX, n) for n in names if "visual" in n)
    assert not any(re.fullmatch(VISION_REGEX, n) for n in names if "language_model" in n)


@pytest.mark.parametrize("target", ["lm", "vision"])
def test_one_step_changes_only_trainable_tensors(target):
    model = apply_lora(tiny_model(), target)
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    # LoRA B starts at zero, so take two steps for A to move as well
    for _ in range(2):
        opt.zero_grad()
        model(**tiny_inputs()).loss.backward()
        opt.step()
    trainable = set(trainable_names(model))
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and changed <= trainable
    assert any("lora_B" in n for n in changed)


@pytest.mark.parametrize("target", ["lm", "vision"])
def test_save_then_load_reproduces_logits(tmp_path, target):
    model = apply_lora(tiny_model(), target)
    with torch.no_grad():   # make the adapter and merger non-trivial
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    model.eval()
    x = {k: v for k, v in tiny_inputs().items() if k != "labels"}
    with torch.no_grad():
        want = model(**x).logits
    save_adapter(model, target, tmp_path / "adapter")
    reloaded = load_adapter(tiny_model(), target, tmp_path / "adapter")
    with torch.no_grad():
        got = reloaded(**x).logits
    assert torch.allclose(want, got, atol=1e-5)
    base = tiny_model()
    with torch.no_grad():
        assert not torch.allclose(base(**x).logits, got, atol=1e-5)   # the adapter changes something


def test_schedule_warms_up_then_decays_to_zero():
    f = lr_lambda(100, 0.03)
    assert f(0) < f(2) <= 1.0 and abs(f(3) - 1.0) < 1e-9
    assert f(50) < 1.0 and f(99) < 0.01
