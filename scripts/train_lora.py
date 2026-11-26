"""LoRA fine-tune of Qwen2.5-VL-3B on the Q06 examples (Q07; Q08 runs it on DTU HPC, Q09 for real).

    python -m scripts.train_lora --target lm --lr 1e-4 --seed 0 --out runs/lm_lr1e-4_s0
    python -m scripts.train_lora --target vision --lr 1e-4 --seed 0 --out runs/vision_lr1e-4_s0 --eval-dev
    python -m scripts.train_lora --target lm --limit 32 --max-steps 8 --out /tmp/smoke   # smoke
    python -m scripts.train_lora ... --resume          # continue from DIR/checkpoint after a wall-time stop

Writes DIR/adapter/ (PEFT; plus merger.safetensors for vision), DIR/train_log.csv (step, loss, lr, seconds),
DIR/config.json (every argument, git commit, dataset stats), DIR/summary.json and, with --eval-dev,
DIR/dev_metric.json (word image -> English accuracy on dev classes, es/ru/ar and mean: the sweep metric).
dtype: bfloat16 on A100/A40/L40S (default), float16 with a GradScaler, float32 for CPU/Mac smoke runs.
"""

from __future__ import annotations

import argparse

from src.ft_train import TrainConfig, train


def main() -> None:
    d = TrainConfig(target="lm", out="")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", choices=("lm", "vision"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=d.dtype)
    ap.add_argument("--rank", type=int, default=d.rank)
    ap.add_argument("--alpha", type=int, default=d.alpha)
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--epochs", type=float, default=d.epochs)
    ap.add_argument("--batch", type=int, default=d.batch, help="effective batch")
    ap.add_argument("--micro-batch", type=int, default=d.micro_batch)
    ap.add_argument("--warmup", type=float, default=d.warmup)
    ap.add_argument("--clip", type=float, default=d.clip)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=d.save_every)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--eval-dev", action="store_true")
    ap.add_argument("--dev-limit", type=int, default=None)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = TrainConfig(target=a.target, out=a.out, lr=a.lr, seed=a.seed, dtype=a.dtype, rank=a.rank, alpha=a.alpha,
                      dropout=a.dropout, epochs=a.epochs, batch=a.batch, micro_batch=a.micro_batch, warmup=a.warmup,
                      clip=a.clip, max_steps=a.max_steps, limit=a.limit, save_every=a.save_every,
                      max_minutes=a.max_minutes, eval_dev=a.eval_dev, dev_limit=a.dev_limit, data_dir=a.data_dir)
    train(cfg, resume=a.resume)


if __name__ == "__main__":
    main()
