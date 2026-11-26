"""LoRA fine-tune of Qwen2.5-VL-3B (Q07, ADR-QL01, ADR-QL04, PLAN "Training contract").

Two placements:
- `lm` (run A): LoRA on every attention and MLP projection of the 36 language-model layers; vision and
  merger frozen.
- `vision` (run B): LoRA on every ViT block's attention and MLP projections, and the merger trained fully;
  the language model frozen.
Modules are chosen by full-path regex: the ViT and the LM share the names gate_proj, up_proj, down_proj.
Defaults (rank 16, alpha 32, dropout 0.05, AdamW, cosine with 3% warm-up, effective batch 16, 2 epochs,
clipping 1.0) are PLAN's; every one is a flag of scripts/train_lora.py.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

LM_REGEX = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
VISION_REGEX = r"model\.visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate|up|down)_proj)"
MERGER = "model.visual.merger"
TARGETS = {"lm": LM_REGEX, "vision": VISION_REGEX}
MERGER_FILE = "merger.safetensors"


@dataclass
class TrainConfig:
    target: str
    out: str
    lr: float = 1e-4
    seed: int = 0
    dtype: str = "bfloat16"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    epochs: float = 2.0
    batch: int = 16              # effective batch (micro x accumulation)
    micro_batch: int = 4
    warmup: float = 0.03
    weight_decay: float = 0.0
    clip: float = 1.0
    max_steps: int | None = None  # optimizer steps; None = epochs x examples / batch
    limit: int | None = None      # use only the first N training examples (after the seeded shuffle)
    save_every: int = 200         # optimizer steps between checkpoints
    max_minutes: float | None = None  # stop cleanly (with a checkpoint) before the job's wall time ends
    eval_dev: bool = False
    dev_limit: int | None = None
    data_dir: str = "data/finetune"
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    extra: dict = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_dtype(name: str):
    import torch

    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def apply_lora(model, target: str, rank: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Wrap `model` (a Qwen2.5-VL ForConditionalGeneration) with LoRA for `target`; freeze everything else
    except, for `vision`, the merger. Returns the PEFT model."""
    from peft import LoraConfig, get_peft_model

    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=TARGETS[target], bias="none")
    peft_model = get_peft_model(model, cfg)
    if target == "vision":
        for p in merger_of(peft_model).parameters():
            p.requires_grad_(True)
            p.data = p.data.float()   # trained in float32 like the LoRA weights
    return peft_model


def merger_of(peft_model):
    return peft_model.get_base_model().model.visual.merger


def trainable_names(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def build_model(target: str, dtype: str, model_id: str, rank=16, alpha=32, dropout=0.05, device=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch_dtype(dtype))
    model.config.use_cache = False
    model = apply_lora(model, target, rank, alpha, dropout)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device), processor


def save_adapter(model, target: str, out_dir: Path) -> None:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    if target == "vision":
        save_file({k: v.detach().cpu().contiguous() for k, v in merger_of(model).state_dict().items()},
                  out_dir / MERGER_FILE)


def load_adapter(base_model, target: str, adapter_dir: Path):
    """Base model + saved adapter (and merger for `vision`), ready for inference."""
    from peft import PeftModel
    from safetensors.torch import load_file

    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    if target == "vision":
        merger = merger_of(model)
        state = load_file(str(Path(adapter_dir) / MERGER_FILE))
        merger.load_state_dict({k: v.to(next(merger.parameters()).dtype) for k, v in state.items()})
    return model.eval()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "describe", "--always", "--dirty"], text=True).strip()
    except Exception:
        return "unknown"


def lr_lambda(total: int, warmup: float):
    """Linear warm-up over `warmup` of the steps, then cosine to 0."""
    w = max(1, int(round(total * warmup)))

    def f(step: int) -> float:
        if step < w:
            return (step + 1) / w
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(1, total - w))))

    return f


def eval_dev(model, processor, examples: list[dict], split_rows: list[dict], device, max_new_tokens: int = 12) -> dict:
    """V+3-style accuracy on dev word images -> English, per language and their mean (the sweep metric).
    A reply is correct if it contains one of the class's English ImageNet synonyms (src.behaviour)."""
    import torch
    from PIL import Image

    from src.behaviour import is_correct, names_of
    from src.ft_dataset import load_image, prompt

    english = {int(r["imagenet_index"]): names_of(r["class_name"], []) for r in split_rows}
    words = [e for e in examples if e["kind"] == "word"]
    hits: dict[str, list[bool]] = {}
    model.eval()
    for e in words:
        inputs = processor(text=[prompt(processor, e["question"])], images=[Image.fromarray(load_image(e, None))],
                           return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        reply = processor.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        hits.setdefault(e["lang"], []).append(is_correct(reply, english[e["imagenet_index"]]))
    out = {f"dev_{l}": float(np.mean(v)) for l, v in sorted(hits.items())}
    out["dev_mean"] = float(np.mean([out[f"dev_{l}"] for l in ("es", "ru", "ar") if f"dev_{l}" in out]))
    out["dev_n"] = len(words)
    return out


def train(cfg: TrainConfig, resume: bool = False) -> dict:
    """Train, checkpoint, save the adapter; returns a summary dict (also written to out/summary.json)."""
    import torch

    from src.ft_dataset import PhotoStore, collate, encode, load_image

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint"
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = build_model(cfg.target, cfg.dtype, cfg.model_id, cfg.rank, cfg.alpha, cfg.dropout, device)

    data = Path(cfg.data_dir)
    train_ex = read_jsonl(data / "examples_train.jsonl")
    if cfg.limit:  # a fixed seeded subset, for smoke and timing runs
        keep = np.random.default_rng(cfg.seed).permutation(len(train_ex))[:cfg.limit]
        train_ex = [train_ex[i] for i in sorted(keep)]
    n_ex = len(train_ex)
    perms: dict[int, np.ndarray] = {}

    def example(global_index: int) -> dict:
        """The data order: each epoch is its own seeded shuffle, so a resumed run sees the same order."""
        epoch, pos = divmod(global_index, n_ex)
        if epoch not in perms:
            perms[epoch] = np.random.default_rng([cfg.seed, epoch]).permutation(n_ex)
        return train_ex[perms[epoch][pos]]
    accum = max(1, cfg.batch // cfg.micro_batch)
    steps_per_epoch = max(1, n_ex // (cfg.micro_batch * accum))
    total = cfg.max_steps or max(1, int(round(cfg.epochs * steps_per_epoch)))

    from scripts.build_ft_dataset import parquet_paths

    wanted = {(e["photo"]["file"], e["photo"]["row"]) for e in train_ex if e["kind"] == "photo"}
    photos = PhotoStore(parquet_paths(), wanted) if wanted else None

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, cfg.warmup))
    use_amp = cfg.dtype in ("float16", "bfloat16") and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.dtype == "float16" and device == "cuda")

    step = start_step = 0
    if resume and (ckpt / "state.pt").exists():
        state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["trainable"], strict=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        step = start_step = state["step"]
        random.setstate(state["py_rng"]); np.random.set_state(state["np_rng"]); torch.set_rng_state(state["torch_rng"])
        print(f"resumed at step {step}", flush=True)

    config = {**asdict(cfg), "git_commit": git_commit(), "examples": n_ex, "steps_total": total,
              "accumulation": accum, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
              "trainable_params": sum(p.numel() for p in params),
              "dataset_stats": json.loads((data / "dataset_stats.json").read_text()) if (data / "dataset_stats.json").exists() else None}
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str) + "\n")
    print(f"target {cfg.target}: {config['trainable_params']:,} trainable parameters; {n_ex} examples, "
          f"{total} optimizer steps of {cfg.micro_batch}x{accum}", flush=True)

    log_path = out / "train_log.csv"
    new_log = not (resume and log_path.exists())
    log = open(log_path, "a" if not new_log else "w", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["step", "loss", "lr", "seconds"])

    def save_checkpoint():
        ckpt.mkdir(exist_ok=True)
        trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"trainable": trainable, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, ckpt / "state.pt.tmp")
        (ckpt / "state.pt.tmp").replace(ckpt / "state.pt")

    t0 = time.time()
    model.train()
    stopped_early = False
    while step < total:
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for a in range(accum):
            first = (step * accum + a) * cfg.micro_batch
            batch_ex = [example(first + k) for k in range(cfg.micro_batch)]
            enc = [encode(processor, e, load_image(e, photos)) for e in batch_ex]
            batch = {k: v.to(device) for k, v in collate(processor, enc).items()}
            batch["pixel_values"] = batch["pixel_values"].to(torch_dtype(cfg.dtype))
            with torch.autocast("cuda", dtype=torch_dtype(cfg.dtype), enabled=use_amp):
                loss = model(**batch).loss / accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        elapsed = time.time() - t0
        writer.writerow([step, f"{loss_sum:.5f}", f"{sched.get_last_lr()[0]:.3e}", f"{elapsed:.1f}"])
        log.flush()
        if step % 10 == 0 or step == total:
            print(f"step {step}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{elapsed / (step - start_step):.2f} s/step", flush=True)
        if step % cfg.save_every == 0:
            save_checkpoint()
        if cfg.max_minutes and elapsed / 60 > cfg.max_minutes and step < total:
            save_checkpoint()
            stopped_early = True
            print(f"stopping at step {step} after {elapsed / 60:.1f} min (--max-minutes); resume with --resume", flush=True)
            break
    log.close()

    summary = {"target": cfg.target, "lr": cfg.lr, "seed": cfg.seed, "steps": step, "steps_total": total,
               "finished": not stopped_early, "seconds": round(time.time() - t0, 1),
               "final_loss": loss_sum, "gpu": config["gpu"],
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None}
    if not stopped_early:
        save_adapter(model, cfg.target, out / "adapter")
        if cfg.eval_dev:
            split_rows = list(csv.DictReader(open(data / "split.tsv", encoding="utf-8"), delimiter="\t"))
            dev = read_jsonl(data / "examples_dev.jsonl")
            dev = [e for e in dev if e["kind"] == "word"]
            if cfg.dev_limit:
                dev = dev[:: max(1, len(dev) // cfg.dev_limit)][:cfg.dev_limit]
            metric = eval_dev(model, processor, dev, split_rows, device)
            (out / "dev_metric.json").write_text(json.dumps(metric, indent=1) + "\n")
            summary.update(metric)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("summary", json.dumps(summary), flush=True)
    return summary
