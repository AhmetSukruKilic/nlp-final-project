"""Train one text-rate model from random weights and measure it on the word images (ADR-TR03, TR05, TR08, TR10).

    python -m scripts.textrate_train --data DIR --rate 20 --seed 1             # ResNet-18, 60 epochs
    python -m scripts.textrate_train --data DIR --seed 0 --epochs 0            # untrained baseline

Writes <out>/<run_id>.csv (one row per word image, 360) and <out>/<run_id>.json; <out> defaults to
results/<user>/textrate/runs. Training checkpoints every epoch to <ckpt-dir>/<run_id>.pt and resumes from it,
so rerunning the same command after a disconnect continues where it stopped. A run whose json exists is
skipped ("done") unless --force-eval, which re-evaluates the saved final weights without training.

Randomness: model init from torch.manual_seed(seed); the text subset from text_subset(labels, rate, seed);
crop, flip and pasting of photo i in epoch e from np.random.default_rng((seed, e, i)); the shuffle order of
epoch e from a torch.Generator seeded with (seed, e). So a resumed run sees exactly the batches of an
uninterrupted one, whatever the number of workers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.compare import correct_ranks, similarity
from src.config import DOWNLOAD_DIR, IMG_SIZE, ROOT, TEXTRATE_DIR
from src.embed import pick_device
from src.textrate import CLASSES, TEST_LANGS, paste_word, text_subset, word_images

# ADR-TR03 training settings. Changing any of these needs a new ADR (ADR-TR13).
BASE_LR = 0.2          # for batch 256, scaled linearly with the batch size
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 3
EPOCHS = 60
BATCH_SIZE = 256
CROP_SCALE = (0.35, 1.0)
CROP_RATIO = (3 / 4, 4 / 3)  # torchvision RandomResizedCrop default
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EVAL_BATCH = 128

CSV_COLUMNS = ["run_id", "arch", "train", "rate", "seed", "epochs", "lang", "font", "font_seen", "size", "word",
               "rank", "hit", "head_pred", "head_hit"]

FeatureFn = Callable[[torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------------------------- data

def normalise(img: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, H, W) float32 with ImageNet mean/std."""
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def center_crop(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]


def random_resized_crop(img: np.ndarray, rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    """torchvision's RandomResizedCrop(size, scale=CROP_SCALE) algorithm, drawn from `rng`, bilinear resize."""
    h, w = img.shape[:2]
    area = h * w
    log_ratio = (math.log(CROP_RATIO[0]), math.log(CROP_RATIO[1]))
    for _ in range(10):
        target = area * rng.uniform(*CROP_SCALE)
        ratio = math.exp(rng.uniform(*log_ratio))
        cw = int(round(math.sqrt(target * ratio)))
        ch = int(round(math.sqrt(target / ratio)))
        if 0 < cw <= w and 0 < ch <= h:
            top = int(rng.integers(0, h - ch + 1))
            left = int(rng.integers(0, w - cw + 1))
            break
    else:  # fallback as in torchvision: central crop at the clamped ratio
        in_ratio = w / h
        if in_ratio < CROP_RATIO[0]:
            cw, ch = w, int(round(w / CROP_RATIO[0]))
        elif in_ratio > CROP_RATIO[1]:
            ch, cw = h, int(round(h * CROP_RATIO[1]))
        else:
            cw, ch = w, h
        top, left = (h - ch) // 2, (w - cw) // 2
    crop = Image.fromarray(img[top:top + ch, left:left + cw])
    return np.asarray(crop.resize((size, size), Image.BILINEAR), dtype=np.uint8)


class TextRateTrain(Dataset):
    """Train photos in RAM: random-resized crop, flip, then the class word pasted if in the text subset."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, text_mask: np.ndarray, seed: int):
        if not len(images) == len(labels) == len(text_mask):
            raise ValueError("images, labels and text_mask must have equal length")
        self.images, self.labels, self.text_mask, self.seed = images, labels, text_mask, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = random_resized_crop(self.images[i], rng)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        img = np.ascontiguousarray(img)
        label = int(self.labels[i])
        if self.text_mask[i]:
            img = paste_word(img, CLASSES[label], rng)
        return normalise(img), label


def load_npz(path: Path, max_per_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        images, labels = z["images"], z["labels"].astype(np.int64)
    if max_per_class is not None:
        keep = np.concatenate([np.flatnonzero(labels == c)[:max_per_class] for c in range(len(CLASSES))])
        keep.sort()
        images, labels = images[keep], labels[keep]
    return images, labels


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# ---------------------------------------------------------------------------------------------- models

def build_resnet18(seed: int) -> tuple[nn.Module, FeatureFn]:
    """ResNet-18 with random weights (ADR-TR03) and a function giving its 512-d global-average-pool output."""
    from torchvision.models import resnet18

    torch.manual_seed(seed)
    model = resnet18(weights=None, num_classes=len(CLASSES))
    body = nn.Sequential(*list(model.children())[:-1])  # shares the model's modules, drops fc

    def feature_fn(x: torch.Tensor) -> torch.Tensor:
        return body(x).flatten(1)

    return model, feature_fn


ARCHS: dict[str, Callable[[int], tuple[nn.Module, FeatureFn]]] = {"resnet18": build_resnet18}


# ---------------------------------------------------------------------------------------------- training

def lr_lambda(steps_per_epoch: int, epochs: int) -> Callable[[int], float]:
    """Linear warm-up over WARMUP_EPOCHS, then cosine to 0 at the last step; stepped once per batch."""
    warm = WARMUP_EPOCHS * steps_per_epoch
    total = epochs * steps_per_epoch

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    return f


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    # torch.load(map_location=device) moves these ByteTensors to the GPU; the setters need them on the CPU.
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def train_supervised(model: nn.Module, train_ds: TextRateTrain, *, epochs: int, batch_size: int, workers: int,
                     seed: int, device: str, ckpt_path: Path, stop_after: int | None = None) -> bool:
    """Cross-entropy training per ADR-TR03, checkpointing every epoch to `ckpt_path` and resuming from it.

    Returns True when all `epochs` are done. `stop_after` (tests only) stops after that many epochs in total,
    as a disconnect would.
    """
    model.to(device)
    lr = BASE_LR * batch_size / 256
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    drop_last = len(train_ds) % batch_size == 1  # a batch of one breaks BatchNorm
    steps = len(train_ds) // batch_size if drop_last else math.ceil(len(train_ds) / batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, epochs))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    start = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        _set_rng_state(ck["rng"])
        start = ck["epoch"]
        print(f"resumed from {ckpt_path} after epoch {start}", flush=True)

    for epoch in range(start, epochs):
        if stop_after is not None and epoch >= stop_after:
            return False
        model.train()
        train_ds.set_epoch(epoch)
        gen = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=workers,
                            worker_init_fn=_worker_init, drop_last=drop_last, pin_memory=device == "cuda",
                            persistent_workers=False)
        t0, total, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(y)
            n += len(y)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "rng": _rng_state()}, tmp)
        os.replace(tmp, ckpt_path)
        print(f"epoch {epoch + 1}/{epochs} loss {total / max(n, 1):.4f} lr {sched.get_last_lr()[0]:.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
    return True


TRAINERS = {"sup": train_supervised}


# ---------------------------------------------------------------------------------------------- evaluation

@torch.no_grad()
def _forward(model: nn.Module, feature_fn: FeatureFn, images: np.ndarray, device: str,
             crop: bool) -> tuple[np.ndarray, np.ndarray]:
    feats, logits = [], []
    for i in range(0, len(images), EVAL_BATCH):
        batch = [center_crop(im) if crop else im for im in images[i:i + EVAL_BATCH]]
        x = torch.stack([normalise(im) for im in batch]).to(device)
        feats.append(feature_fn(x).float().cpu().numpy())
        logits.append(model(x).float().cpu().numpy())
    return np.concatenate(feats), np.concatenate(logits)


def evaluate(model: nn.Module, feature_fn: FeatureFn, val: tuple[np.ndarray, np.ndarray],
             device: str) -> tuple[pd.DataFrame, float]:
    """ADR-TR08: per (lang, font, size) block of 10 word images, rank of the own class among the class means of
    the val-photo features (centered cosine); plus the head's argmax on word images and val photos."""
    model.to(device).eval()
    images, labels = val
    feats, logits = _forward(model, feature_fn, images, device, crop=True)
    photo_acc = float((logits.argmax(1) == labels).mean())
    means = np.stack([feats[labels == c].mean(axis=0) for c in range(len(CLASSES))])
    parts = []
    for lang in TEST_LANGS:
        imgs, table = word_images(lang)
        wf, wl = _forward(model, feature_fn, imgs, device, crop=False)
        ranks = np.empty(len(table), dtype=np.int64)
        for b in range(0, len(table), len(CLASSES)):
            blk = slice(b, b + len(CLASSES))
            if not (table["label"].to_numpy()[blk] == np.arange(len(CLASSES))).all():
                raise ValueError("word_images block is not in CLASSES order")
            ranks[blk] = correct_ranks(similarity(wf[blk], means, centered=True))
        pred = wl.argmax(1)
        t = table.copy()
        t["rank"] = ranks
        t["hit"] = (ranks == 1).astype(int)
        t["head_pred"] = [CLASSES[p] for p in pred]
        t["head_hit"] = (pred == t["label"].to_numpy()).astype(int)
        parts.append(t)
    return pd.concat(parts, ignore_index=True), photo_acc


# ---------------------------------------------------------------------------------------------- run

def run_id_for(arch: str, train: str, rate: int, seed: int, epochs: int) -> str:
    if epochs == 0:
        return f"{arch}-untrained-s{seed}"
    return f"{arch}-{train}-r{rate:02d}-s{seed}"


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=False).stdout.strip()
    except OSError:
        out = ""
    return out or "unknown"


def run(args: argparse.Namespace, stop_after: int | None = None) -> str:
    """One run; returns "done", "skipped" or "stopped" (stop_after hit)."""
    trained = args.epochs > 0
    rid = run_id_for(args.arch, args.train, args.rate, args.seed, args.epochs)
    out_dir = Path(args.out)
    json_path, csv_path = out_dir / f"{rid}.json", out_dir / f"{rid}.csv"
    ckpt_path = Path(args.ckpt_dir) / f"{rid}.pt"
    if json_path.exists() and not args.force_eval:
        print(f"{rid}: done ({json_path} exists; --force-eval to re-evaluate)")
        return "skipped"
    device = args.device or pick_device()
    data = Path(args.data)
    val = load_npz(data / "val.npz")
    model, feature_fn = ARCHS[args.arch](args.seed)

    n_train = n_text = 0
    seconds = 0.0
    if trained:
        if args.force_eval and json_path.exists():
            if not ckpt_path.exists():
                raise FileNotFoundError(f"--force-eval needs the final checkpoint {ckpt_path}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ck["epoch"] != args.epochs:
                raise RuntimeError(f"{ckpt_path} is at epoch {ck['epoch']}, not {args.epochs}")
            model.load_state_dict(ck["model"])
            prev = json.loads(json_path.read_text())
            n_train, n_text, seconds = prev["n_train"], prev["n_text_photos"], prev["train_seconds"]
        else:
            images, labels = load_npz(data / "train.npz", args.max_per_class)
            mask = text_subset(labels, args.rate, args.seed)
            n_train, n_text = len(labels), int(mask.sum())
            print(f"{rid}: {n_train} train photos, {n_text} with text, device {device}", flush=True)
            ds = TextRateTrain(images, labels, mask, args.seed)
            t0 = time.time()
            finished = TRAINERS[args.train](model, ds, epochs=args.epochs, batch_size=args.batch_size,
                                            workers=args.workers, seed=args.seed, device=device,
                                            ckpt_path=ckpt_path, stop_after=stop_after)
            seconds = time.time() - t0
            if not finished:
                return "stopped"

    rows, photo_acc = evaluate(model, feature_fn, val, device)
    rows.insert(0, "run_id", rid)
    rows.insert(1, "arch", args.arch)
    rows.insert(2, "train", args.train if trained else "untrained")
    rows.insert(3, "rate", args.rate if trained else pd.NA)
    rows.insert(4, "seed", args.seed)
    rows.insert(5, "epochs", args.epochs)
    rows = rows[CSV_COLUMNS]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(csv_path, index=False)
    meta = {"run_id": rid, "arch": args.arch, "train": args.train if trained else "untrained",
            "rate": args.rate if trained else None, "seed": args.seed, "epochs": args.epochs,
            "photo_acc": photo_acc, "train_seconds": round(seconds, 1), "device": device, "git_sha": git_sha(),
            "n_train": n_train, "n_text_photos": n_text,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    json_path.write_text(json.dumps(meta, indent=1) + "\n")
    hits = rows.groupby("lang").hit.mean().round(3).to_dict()
    print(f"{rid}: photo_acc {photo_acc:.3f}, rank-1 {hits} -> {csv_path}")
    return "done"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with train.npz and val.npz")
    ap.add_argument("--arch", choices=sorted(ARCHS), default="resnet18")
    ap.add_argument("--train", choices=sorted(TRAINERS), default="sup")
    ap.add_argument("--rate", type=int, default=0, help="percent of each class's train photos with text")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="0 = untrained baseline (ADR-TR10)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--ckpt-dir", type=Path, default=DOWNLOAD_DIR / "textrate_ckpt")
    ap.add_argument("--out", type=Path, default=TEXTRATE_DIR / "runs")
    ap.add_argument("--force-eval", action="store_true", help="re-evaluate a finished run from its checkpoint")
    ap.add_argument("--max-per-class", type=int, default=None, help="smoke only: cap train photos per class")
    ap.add_argument("--device", default=None, help="default: mps, then cuda, then cpu")
    args = ap.parse_args(argv)
    if args.epochs < 0:
        ap.error("--epochs must be >= 0")
    if not 0 <= args.rate <= 100:
        ap.error("--rate must be 0-100")
    return args


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
