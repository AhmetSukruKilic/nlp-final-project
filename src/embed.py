"""Model loading and batched word-direction computation. See SPEC.md section 6.5."""

from __future__ import annotations

import json
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from src.config import BATCH_SIZE, MODELS, SEED, ModelSpec, RenderSetting
from src.render import render_pair
from src.vocab import Vocab


class Encoder(Protocol):
    key: str
    dim: int

    def __call__(self, images: np.ndarray) -> np.ndarray: ...  # (B,224,224,3) uint8 -> (B,D) float32


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class _HFEncoder:
    def __init__(self, spec: ModelSpec, device: str):
        self.key = spec.key
        self.dim = spec.dim
        self._spec = spec
        self._device = device
        self._mean = torch.tensor(spec.mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(spec.std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

        from transformers import AutoModel, CLIPVisionModel, ViTConfig, ViTModel

        self._timm_pre_norm: dict[str, torch.Tensor] = {}
        if spec.loader == "timm":
            import timm

            # Same DINOv3 weights as Meta's gated HF repos, hosted ungated by the timm org.
            self._model = timm.create_model(spec.hf_id, pretrained=True, img_size=224)
            # Paper: class token before the final norm. timm applies `norm` inside forward_features,
            # so capture its input. Prefix tokens are [cls, registers...], so cls is index 0.
            assert getattr(self._model, "cls_token", None) is not None  # _pos_embed puts cls first
            self._model.norm.register_forward_hook(
                lambda mod, inp, out: self._timm_pre_norm.__setitem__("x", inp[0])
            )
        elif spec.loader == "untrained":
            torch.manual_seed(SEED)
            cfg = ViTConfig(image_size=224, patch_size=16, hidden_size=768, num_hidden_layers=12,
                            num_attention_heads=12, intermediate_size=3072)
            self._model = ViTModel(cfg, add_pooling_layer=False)
        elif spec.loader == "clip_vision":
            self._model = CLIPVisionModel.from_pretrained(spec.hf_id)
        else:
            self._model = AutoModel.from_pretrained(spec.hf_id)
        self._model.eval().to(device)

    @torch.no_grad()
    def __call__(self, images: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(images).to(self._device).float() / 255.0  # (B,H,W,3)
        x = x.permute(0, 3, 1, 2)  # (B,3,H,W)
        x = (x - self._mean) / self._std
        if self._spec.loader == "timm":
            self._model.forward_features(x)
            return self._timm_pre_norm.pop("x")[:, 0].float().cpu().numpy().astype(np.float32)
        out = self._model(pixel_values=x, output_hidden_states=True)
        # Paper (Gjolbye et al. 2026, sec. on representations): class token from the final transformer
        # block, before the final layer norm, no projection head. hidden_states[-1] is the last block's
        # output before DINOv2's `layernorm` / CLIP's `post_layernorm`.
        cls = out.hidden_states[-1][:, 0]  # (B, D)
        return cls.float().cpu().numpy().astype(np.float32)


def load_encoder(model_key: str, device: str) -> Encoder:
    spec = MODELS[model_key]
    return _HFEncoder(spec, device)


def compute_directions(
    vocab: Vocab,
    backgrounds: list[np.ndarray],
    settings: list[RenderSetting],
    encoders: list[Encoder],
    batch_size: int = BATCH_SIZE,
) -> dict[str, dict[str, np.ndarray]]:
    """Render each (word, bg, setting) pair once; feed the same images to every encoder.

    Returns {model_key: {"word_sum": (N,D) float64, "ctrl_sum": (N,D) float64, "n_samples": (N,) int32}}.
    """
    n_words = len(vocab.words)
    n_bg = len(backgrounds)
    n_settings = len(settings)

    state = {
        enc.key: {
            "word_sum": np.zeros((n_words, enc.dim), dtype=np.float64),
            "ctrl_sum": np.zeros((n_words, enc.dim), dtype=np.float64),
            "n_samples": np.zeros(n_words, dtype=np.int32),
        }
        for enc in encoders
    }

    word_batch: list[np.ndarray] = []
    ctrl_batch: list[np.ndarray] = []
    idx_batch: list[int] = []

    def flush() -> None:
        if not word_batch:
            return
        word_arr = np.stack(word_batch)
        ctrl_arr = np.stack(ctrl_batch)
        idx_arr = np.array(idx_batch)
        for enc in encoders:
            w_emb = enc(word_arr)
            c_emb = enc(ctrl_arr)
            st = state[enc.key]
            for k, widx in enumerate(idx_arr):
                st["word_sum"][widx] += w_emb[k]
                st["ctrl_sum"][widx] += c_emb[k]
                st["n_samples"][widx] += 1
        word_batch.clear()
        ctrl_batch.clear()
        idx_batch.clear()

    for word_idx, word in enumerate(vocab.words):
        for bg_idx in range(n_bg):
            for setting_idx in range(n_settings):
                seed = zlib.crc32(f"{vocab.lang}|{word}|{bg_idx}|{setting_idx}".encode("utf-8"))
                word_img, ctrl_img = render_pair(backgrounds[bg_idx], word, settings[setting_idx], seed)
                word_batch.append(word_img)
                ctrl_batch.append(ctrl_img)
                idx_batch.append(word_idx)
                if len(word_batch) >= batch_size:
                    flush()
    flush()

    return state


def save_embeddings(path: Path, words: Sequence[str], state: dict[str, np.ndarray], meta: dict) -> None:
    n_samples = state["n_samples"]
    word_mean = state["word_sum"] / n_samples[:, None]
    ctrl_mean = state["ctrl_sum"] / n_samples[:, None]
    direction = word_mean - ctrl_mean
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        words=np.array(words, dtype=f"<U32"),
        direction=direction.astype(np.float32),
        word_mean=word_mean.astype(np.float32),
        ctrl_mean=ctrl_mean.astype(np.float32),
        n_samples=n_samples.astype(np.int32),
    )
    meta_path = Path(str(path).replace(".npz", ".meta.json"))
    meta_path.write_text(json.dumps(meta, indent=2))


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def run_and_save(
    model_keys: Sequence[str],
    vocab: Vocab,
    backgrounds: list[np.ndarray],
    settings: list[RenderSetting],
    out_paths: dict[str, Path],
    background_source: str,
) -> dict:
    """Render every (word, bg, setting) pair once and feed it to all `model_keys` (SPEC 6.5), then
    save one npz per model. Returns {"seconds", "device"}."""
    device = pick_device()
    encoders = [load_encoder(k, device) for k in model_keys]
    t0 = time.time()
    state_all = compute_directions(vocab, backgrounds, settings, encoders)
    elapsed = time.time() - t0
    for key in model_keys:
        save_embeddings(
            out_paths[key],
            vocab.words,
            state_all[key],
            meta={
                "model_key": key,
                "hf_id": MODELS[key].hf_id,
                "lang": vocab.lang,
                "n_backgrounds": len(backgrounds),
                "n_settings": len(settings),
                "background_source": background_source,
                "device": device,
                "seconds_all_models": elapsed,
                "models_in_pass": list(model_keys),
                "torch_version": torch.__version__,
                "transformers_version": __import__("transformers").__version__,
            },
        )
    return {"seconds": elapsed, "device": device}
