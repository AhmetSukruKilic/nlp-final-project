"""Collect LoRA training runs into the Q09 tables.

    python -m scripts.collect_ft_runs RUNS_DIR

RUNS_DIR holds one folder per run (as hpc/train.sh writes them: <target>_lr<lr>_s<seed>/ with config.json,
train_log.csv, summary.json, dev_metric.json). Writes results/<user>/core/ft_sweep.csv (seed-0 runs, every
learning rate) and ft_runs.csv (the chosen learning rate per target, seeds 0-2), and prints the pick:
highest dev_mean per target, ties -> the lower learning rate (fixed in Q09 before any run).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.config import CORE_DIR

SWEEP_COLS = ["target", "lr", "seed", "steps", "final_loss", "dev_es", "dev_ru", "dev_ar", "dev_mean", "minutes"]
RUN_COLS = SWEEP_COLS + ["gpu", "git_commit"]


def read_run(d: Path) -> dict | None:
    """One row per finished run folder; None if the run has no summary or did not finish."""
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    if not s.get("finished"):
        return None
    cfg = json.loads((d / "config.json").read_text())
    dev = json.loads((d / "dev_metric.json").read_text()) if (d / "dev_metric.json").exists() else {}
    log = list(csv.DictReader(open(d / "train_log.csv")))
    return {"target": cfg["target"], "lr": float(cfg["lr"]), "seed": int(cfg["seed"]), "steps": int(log[-1]["step"]),
            "final_loss": float(log[-1]["loss"]), **{k: dev.get(k) for k in ("dev_es", "dev_ru", "dev_ar", "dev_mean")},
            "minutes": round(float(log[-1]["seconds"]) / 60, 1), "gpu": cfg.get("gpu"), "git_commit": cfg.get("git_commit")}


def pick(sweep: list[dict]) -> dict[str, float]:
    """Per target: the learning rate with the highest dev_mean; ties -> the lower learning rate."""
    best: dict[str, dict] = {}
    for r in sorted(sweep, key=lambda r: (r["target"], r["lr"])):
        b = best.get(r["target"])
        if b is None or r["dev_mean"] > b["dev_mean"]:
            best[r["target"]] = r
    return {t: r["lr"] for t, r in best.items()}


def write(rows: list[dict], cols: list[str], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["target"], r["lr"], r["seed"])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs_dir", type=Path)
    args = ap.parse_args()
    rows = [r for d in sorted(args.runs_dir.iterdir()) if d.is_dir() and (r := read_run(d))]
    sweep = [r for r in rows if r["seed"] == 0]
    chosen = pick(sweep)
    runs = [r for r in rows if chosen.get(r["target"]) == r["lr"]]
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    write(sweep, SWEEP_COLS, CORE_DIR / "ft_sweep.csv")
    write(runs, RUN_COLS, CORE_DIR / "ft_runs.csv")
    for r in sorted(sweep, key=lambda r: (r["target"], r["lr"])):
        print(f"sweep {r['target']:6s} lr {r['lr']:.0e}: dev_mean {r['dev_mean']:.3f} loss {r['final_loss']:.3f} "
              f"{r['minutes']} min")
    print("chosen:", chosen, "| final runs:", [(r["target"], r["seed"]) for r in runs])


if __name__ == "__main__":
    main()
