"""Frozen encoders. Embedding = class token of the final transformer block, before the final norm
(the paper's choice), no projection head. `enc(images, every_block=True)` returns the class token after
every block instead, (N, L, D), in block order 1..L; its last block equals `enc(images)`."""

from __future__ import annotations

import numpy as np
import torch

from src.config import BATCH_SIZE, MODELS, SEED, ModelSpec


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Encoder:
    def __init__(self, spec: ModelSpec, device: str):
        self.key = spec.key
        self._spec = spec
        self._device = device
        self._mean = torch.tensor(spec.mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(spec.std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._pre_norm: dict[str, torch.Tensor] = {}

        if spec.loader == "timm":
            import timm

            self._model = timm.create_model(spec.hf_id, pretrained=True, img_size=224)
            # timm applies `norm` inside forward_features, so capture its input (cls is token 0).
            self._model.norm.register_forward_hook(lambda mod, inp, out: self._pre_norm.__setitem__("x", inp[0]))
        elif spec.loader == "clip_vision":
            from transformers import CLIPVisionModel

            self._model = CLIPVisionModel.from_pretrained(spec.hf_id)
        elif spec.loader == "untrained":
            from transformers import ViTConfig, ViTModel

            torch.manual_seed(SEED)
            cfg = ViTConfig(image_size=224, patch_size=16, hidden_size=768, num_hidden_layers=12,
                            num_attention_heads=12, intermediate_size=3072)
            self._model = ViTModel(cfg, add_pooling_layer=False)
        else:
            raise ValueError(f"unknown loader: {spec.loader}")
        self._model.eval().to(device)

    @torch.no_grad()
    def _forward(self, images: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(images).to(self._device).float() / 255.0
        x = (x.permute(0, 3, 1, 2) - self._mean) / self._std
        if self._spec.loader == "timm":
            self._model.forward_features(x)
            cls = self._pre_norm.pop("x")[:, 0]
        else:
            cls = self._model(pixel_values=x, output_hidden_states=True).hidden_states[-1][:, 0]
        return cls.float().cpu().numpy()

    @torch.no_grad()
    def _forward_blocks(self, images: np.ndarray) -> np.ndarray:
        """(B,224,224,3) uint8 -> (B,L,D): class token after each transformer block, before the final norm."""
        x = torch.from_numpy(images).to(self._device).float() / 255.0
        x = (x.permute(0, 3, 1, 2) - self._mean) / self._std
        if self._spec.loader == "timm":
            outs: list[torch.Tensor] = []
            hooks = [blk.register_forward_hook(lambda mod, inp, out: outs.append(out[:, 0]))
                     for blk in self._model.blocks]
            try:
                self._model.forward_features(x)
            finally:
                for h in hooks:
                    h.remove()
                self._pre_norm.pop("x", None)
            cls = torch.stack(outs, dim=1)
        else:
            hidden = self._model(pixel_values=x, output_hidden_states=True).hidden_states[1:]
            cls = torch.stack([h[:, 0] for h in hidden], dim=1)
        return cls.float().cpu().numpy()

    def __call__(self, images: np.ndarray, batch_size: int = BATCH_SIZE, every_block: bool = False) -> np.ndarray:
        """(N,224,224,3) uint8 -> (N,D) float32; with every_block=True, (N,L,D), one class token per block."""
        if images.ndim != 4 or images.shape[1:] != (224, 224, 3) or images.dtype != np.uint8:
            raise ValueError(f"expected (N,224,224,3) uint8, got {images.shape} {images.dtype}")
        if every_block:
            return np.concatenate([self._forward_blocks(images[i:i + batch_size])
                                   for i in range(0, len(images), batch_size)])
        return np.concatenate([self._forward(images[i:i + batch_size]) for i in range(0, len(images), batch_size)])


def load_encoder(model_key: str, device: str | None = None) -> Encoder:
    return Encoder(MODELS[model_key], device or pick_device())
