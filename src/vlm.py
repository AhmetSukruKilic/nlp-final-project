"""One vision-language model, three routes per concept, hidden states at every layer (SPEC Part V).

Every input goes through the same chat template: one 224x224 image, then a text slot.

    pixels: image of the written word, FILLER in the text slot
    text:   blank white image,         the word in the text slot
    photo:  photo of the thing,        FILLER in the text slot

The template asks nothing, so no layer is told to name the word. Two read-outs per layer:

    last: the hidden state at the last template token (the position that predicts the first reply token)
    mean: the mean hidden state over all positions

Layer 0 is the input to the first block (token and image embeddings); layer k is the output of block k,
before the final norm.
"""

from __future__ import annotations

import numpy as np

from src.compare import bootstrap_ci, correct_ranks, match_gap, permutation_pvalue, similarity
from src.config import IMG_SIZE, N_BOOT, SEED

VLM_KEY = "qwen25_vl_3b"
VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
FILLER = "."
ROUTES = ("pixels", "text", "photo")
READOUTS = ("last", "mean")
N_PERM_LAYER = 1000


def blank_images(n: int) -> np.ndarray:
    return np.full((n, IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)


def token_ranks(logits: np.ndarray, ids: list[list[int]]) -> np.ndarray:
    """Row i: best rank (1 = highest logit) among the token ids in ids[i]."""
    if logits.ndim != 2 or len(ids) != len(logits):
        raise ValueError(f"need one id list per row, got {logits.shape} and {len(ids)}")
    out = np.empty(len(ids), dtype=np.int64)
    for i, row_ids in enumerate(ids):
        if not row_ids:
            raise ValueError(f"row {i} has no token ids")
        out[i] = int((logits[i] > logits[i, row_ids].max()).sum()) + 1
    return out


def layer_rows(Q: np.ndarray, C: np.ndarray, n_perm: int = N_PERM_LAYER, seed: int = SEED) -> list[dict]:
    """Q, C: (n, layers, D), row i of both = concept i. One dict per layer: queries ranked against
    candidates, each set centered on its own mean, as in Part I. A layer where a set does not vary across
    concepts (the last template token at layer 0 is the same embedding for every input) has no ranking:
    its scores are NaN, not a perfect match."""
    if Q.ndim != 3 or Q.shape != C.shape:
        raise ValueError(f"Q and C must be (n, layers, D) with equal shape, got {Q.shape} and {C.shape}")
    rows = []
    nan = float("nan")
    for layer in range(Q.shape[1]):
        q, c = Q[:, layer], C[:, layer]
        if min(np.ptp(q, axis=0).max(), np.ptp(c, axis=0).max()) == 0:
            rows.append({"layer": layer, "n": len(q), "top1": nan, "ci_low": nan, "ci_high": nan,
                         "median_rank": nan, "gap": nan, "p": nan})
            continue
        S = similarity(q, c)
        ranks = correct_ranks(S)
        low, high = bootstrap_ci(ranks == 1, N_BOOT, seed)
        rows.append({"layer": layer, "n": len(S), "top1": float((ranks == 1).mean()), "ci_low": low, "ci_high": high,
                     "median_rank": float(np.median(ranks)), "gap": match_gap(S),
                     "p": permutation_pvalue(S, n_perm, seed)})
    return rows


def adapter_target(adapter_dir) -> str:
    """`lm` or `vision`, from the saved adapter's target_modules (the Q07 regexes) and merger file."""
    import json
    from pathlib import Path

    from src.ft_train import MERGER_FILE, TARGETS

    d = Path(adapter_dir)
    modules = json.loads((d / "adapter_config.json").read_text())["target_modules"]
    found = [t for t, regex in TARGETS.items() if modules == regex]
    if len(found) != 1:
        raise ValueError(f"{d}: target_modules {modules!r} is neither Q07 target ({sorted(TARGETS)})")
    if found[0] == "vision" and not (d / MERGER_FILE).exists():
        raise ValueError(f"{d}: vision adapter without {MERGER_FILE}")
    return found[0]


def merge_adapter(model, adapter_dir):
    """Base model + Q07 adapter (and its trained merger for `vision`), merged into plain modules.
    The result has no PEFT wrappers, so the same module paths and hooks work as for the base model."""
    from src.ft_train import load_adapter

    return load_adapter(model, adapter_target(adapter_dir), adapter_dir).merge_and_unload().eval()


class VLM:
    def __init__(self, model_id: str = VLM_ID, device: str | None = None, adapter: str | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from src.embed import pick_device

        self.model_id = model_id
        self.adapter = adapter
        self.device = device or pick_device()
        self.processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32)
        if adapter is not None:
            model = merge_adapter(model, adapter)  # before the hooks, so they sit on plain decoder layers
        self._attach(model.eval().to(self.device))

    def _attach(self, model) -> None:
        self.model = model
        self._lm = self.model.model.language_model
        self._captured: list = []
        self._lm.layers[0].register_forward_pre_hook(self._keep_input, with_kwargs=True)
        for block in self._lm.layers:
            block.register_forward_hook(self._keep_output)
        self.n_layers = len(self._lm.layers) + 1

    def _keep_input(self, module, args, kwargs):
        self._captured.append(args[0] if args else kwargs["hidden_states"])

    def _keep_output(self, module, args, output):
        self._captured.append(output[0] if isinstance(output, tuple) else output)

    def prompt(self, slot: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": slot}]}]
        return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def _inputs(self, images: np.ndarray, slots: list[str]):
        from PIL import Image

        pil = [Image.fromarray(im) for im in images]
        return self.processor(text=[self.prompt(s) for s in slots], images=pil, return_tensors="pt",
                              padding=True).to(self.device)

    def states(self, images: np.ndarray, slots: list[str], batch_size: int = 16) -> dict[str, np.ndarray]:
        """(N,224,224,3) uint8 and N slot strings -> {"last": (N, layers, D), "mean": (N, layers, D)}."""
        import torch

        if images.ndim != 4 or images.shape[1:] != (IMG_SIZE, IMG_SIZE, 3) or images.dtype != np.uint8:
            raise ValueError(f"expected (N,{IMG_SIZE},{IMG_SIZE},3) uint8, got {images.shape} {images.dtype}")
        if len(slots) != len(images):
            raise ValueError(f"{len(images)} images but {len(slots)} slots")
        # Batch only prompts of equal token length, so nothing is padded.
        lengths = [len(self.processor.tokenizer(s, add_special_tokens=False).input_ids) for s in slots]
        order = sorted(range(len(slots)), key=lambda i: lengths[i])
        out = {r: np.empty((len(slots), self.n_layers, self._lm.config.hidden_size), dtype=np.float32)
               for r in READOUTS}
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and stop - start < batch_size and lengths[order[stop]] == lengths[order[start]]:
                stop += 1
            idx = order[start:stop]
            inputs = self._inputs(images[idx], [slots[i] for i in idx])
            if not bool(inputs["attention_mask"].all()):
                raise RuntimeError("padding found in a batch of equal-length prompts")
            self._captured.clear()
            with torch.no_grad():
                self.model(**inputs)
            if len(self._captured) != self.n_layers:
                raise RuntimeError(f"captured {len(self._captured)} states, expected {self.n_layers}")
            H = torch.stack(self._captured, dim=1).float()  # (batch, layers, tokens, D)
            self._captured.clear()
            out["last"][idx] = H[:, :, -1].cpu().numpy()
            out["mean"][idx] = H.mean(dim=2).cpu().numpy()
            start = stop
        return out

    def image_token_count(self) -> int:
        """Image tokens the template spends on one 224x224 image."""
        inputs = self._inputs(blank_images(1), [FILLER])
        return int((inputs["input_ids"] == self.model.config.image_token_id).sum())

    def lens(self, vectors: np.ndarray) -> np.ndarray:
        """Logit lens: final norm, then the output layer. (N, D) -> (N, vocabulary) float32."""
        import torch

        with torch.no_grad():
            v = torch.from_numpy(np.ascontiguousarray(vectors)).to(self.device)
            return self.model.lm_head(self._lm.norm(v)).float().cpu().numpy()

    def first_token_ids(self, word: str) -> list[int]:
        """First sub-token of the word as it could open a reply: with and without a leading space,
        lower-case and capitalized."""
        tok = self.processor.tokenizer
        forms = {word, " " + word, word.capitalize(), " " + word.capitalize()}
        return sorted({tok(f, add_special_tokens=False).input_ids[0] for f in forms})

    def reply(self, image: np.ndarray, slot: str, max_new_tokens: int = 12) -> str:
        """What the model writes next; a sanity check that the template works."""
        import torch

        inputs = self._inputs(image[None], [slot])
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        self._captured.clear()
        return self.processor.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
