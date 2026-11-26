"""Stage diagnostic for Qwen2.5-VL-3B (Q15, ADR-QL13) and the training gate (ADR-QL14).

Scoring only: the embeddings come from crosslang-cosine C11 (`qwen_states_qwen25_vl_3b.npz`, ADR-QL16).
Every stage is scored with `src.vlm.layer_rows` (each set centered on its own mean, rank-1 among the 50
concepts, bootstrap interval, centered cosine gap, permutation p), plus the mean cosine of right pairs
(diagonal) and of wrong pairs (off-diagonal), centered and raw.

Stages: S0 patch embedding, S1 ViT output, S2 merger output (all pooled per image, C11), S3 LM layers 0-36
(last-token read-out, as Part V), S4 the text reply (V+3).
"""

from __future__ import annotations

import numpy as np

from src.compare import bootstrap_ci, similarity
from src.config import N_BOOT, SEED
from src.vlm import N_PERM_LAYER, layer_rows

CHANCE = 0.02  # 1 in 50 concepts
VERDICTS = ("train-A", "train-B", "rethink", "drop", "none")


def cosine_columns(Q: np.ndarray, C: np.ndarray) -> dict:
    """Mean cosine of right pairs (diagonal) and wrong pairs (off-diagonal); centered and raw. Q, C: (n, D)."""
    out = {}
    for suffix, centered in (("", True), ("_raw", False)):
        S = similarity(Q, C, centered=centered)
        off = ~np.eye(len(S), dtype=bool)
        out[f"cos_match{suffix}"] = float(np.diag(S).mean())
        out[f"cos_other{suffix}"] = float(S[off].mean())
    return out


def stage_rows(Q: np.ndarray, C: np.ndarray, n_perm: int = N_PERM_LAYER, seed: int = SEED) -> list[dict]:
    """Q, C: (n, D) for one stage, or (n, layers, D) for S3. One dict per layer (one for a pooled stage),
    with `layer_rows`' columns and the four cosine columns."""
    Q3, C3 = (Q[:, None], C[:, None]) if Q.ndim == 2 else (Q, C)
    rows = layer_rows(Q3, C3, n_perm=n_perm, seed=seed)
    for r in rows:
        q, c = Q3[:, r["layer"]], C3[:, r["layer"]]
        if np.isnan(r["top1"]):
            r.update({k: float("nan") for k in ("cos_match", "cos_other", "cos_match_raw", "cos_other_raw")})
        else:
            r.update(cosine_columns(q, c))
    return rows


def reply_row(correct: np.ndarray, seed: int = SEED) -> dict:
    """S4: share of correct replies with its bootstrap interval (no cosine, no permutation)."""
    correct = np.asarray(correct, dtype=float)
    low, high = bootstrap_ci(correct == 1, N_BOOT, seed)
    return {"n": len(correct), "top1": float(correct.mean()), "ci_low": low, "ci_high": high}


def near_chance(row: dict) -> bool:
    """The 95% interval includes chance (0.02), or lies below it."""
    return row["ci_low"] <= CHANCE


def below(row: dict, ref: dict) -> bool:
    """The language's upper bound is below English's lower bound (ADR-QL14)."""
    return row["ci_high"] < ref["ci_low"]


def gate_verdict(lang: dict, en: dict) -> str:
    """ADR-QL14's table, in its order. `lang` and `en` map a stage to its pair-`pixels_photo` row:
    "S0", "S1", "S2", "S3" (the best S3 layer, last-token read-out) and "S4" (ask `english`).

    | S1 and S2 near chance and S3 weak                                | train-B |
    | S1 or S2 clearly above chance, S3 best below English             | train-A |
    | S3 best within English's interval, only S4 english below         | rethink |
    | chance at every stage S0-S4                                      | drop    |
    | within English's interval at S1-S4                               | none    |

    "Drop" is checked first: a language at chance everywhere also has S1 and S2 at chance. A case the
    table does not cover (for example S3 and S4 fine but S1 below English) returns "rethink": it needs a
    person and a new ADR, never an automatic training run.
    """
    stages = ("S0", "S1", "S2", "S3", "S4")
    if all(near_chance(lang[s]) for s in stages):
        return "drop"
    s3_weak = below(lang["S3"], en["S3"])
    if near_chance(lang["S1"]) and near_chance(lang["S2"]) and s3_weak:
        return "train-B"
    if s3_weak:
        return "train-A"
    if below(lang["S4"], en["S4"]):
        return "rethink"
    if not any(below(lang[s], en[s]) for s in ("S1", "S2", "S3", "S4")):
        return "none"
    return "rethink"
