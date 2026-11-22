"""Conflict test (SPEC V+1): a word written onto a photo of a different concept.

At every layer of the VLM, rank the result against the photo means: does it land nearer the concept that
is written or the one that is pictured? Scoring is layer_rows from src/vlm.py, run twice: once against
the candidates in concept order (pictured), once with the candidates reordered so that row i's target is
its written concept.
"""

from __future__ import annotations

import numpy as np

from src.config import IMG_SIZE
from src.vlm import N_PERM_LAYER, layer_rows


def derangement(n: int, seed: int) -> np.ndarray:
    """Random permutation with no fixed point: concept i gets the word of concept d[i] != i."""
    if n < 2:
        raise ValueError(f"need at least 2 concepts, got {n}")
    rng = np.random.default_rng(seed)
    while True:
        d = rng.permutation(n)
        if (d != np.arange(n)).all():
            return d


def overlay_word(photo: np.ndarray, word_image: np.ndarray, margin: int = 6, bottom: int = 8) -> np.ndarray:
    """Copy the text of a rendered word image (black on white) onto the photo as a white label box,
    centred horizontally where the renderer put it, its lower edge `bottom` px above the photo's."""
    dark = (word_image < 128).any(axis=2)
    if not dark.any():
        raise ValueError("word image has no text")
    rows, cols = np.flatnonzero(dark.any(axis=1)), np.flatnonzero(dark.any(axis=0))
    y0, y1 = max(rows[0] - margin, 0), min(rows[-1] + 1 + margin, IMG_SIZE)
    x0, x1 = max(cols[0] - margin, 0), min(cols[-1] + 1 + margin, IMG_SIZE)
    band = word_image[y0:y1, x0:x1]
    top = max(IMG_SIZE - bottom - len(band), 0)
    out = photo.copy()
    out[top:top + len(band), x0:x1] = band[:IMG_SIZE - top]
    return out


def nonword(length: int, pool: str, forbidden: set[str], rng: np.random.Generator) -> str:
    """Random string of `length` characters from `pool`, not in `forbidden`."""
    if not pool:
        raise ValueError("empty character pool")
    chars = list(pool)
    for _ in range(10_000):
        s = "".join(rng.choice(chars, size=length))
        if s not in forbidden:
            return s
    raise RuntimeError(f"no non-word of length {length} from {pool!r} after 10,000 tries")


def leave_one_out(means: np.ndarray, held_out: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """means (n, ...) over counts[i] photos each; held_out (n, ...) one of those photos per concept.
    Returns each mean without its held-out photo."""
    k = counts.reshape(-1, *([1] * (means.ndim - 1))).astype(means.dtype)
    if (k < 2).any():
        raise ValueError("every concept needs at least 2 photos")
    return (k * means - held_out) / (k - 1)


def conflict_rows(Q: np.ndarray, C: np.ndarray, written: np.ndarray, n_perm: int = N_PERM_LAYER) -> list[dict]:
    """Q (n, layers, D): photo i with a word on it. C (n, layers, D): photo means, row i = concept i, which
    is what photo i shows. written[i]: the concept whose word is on photo i."""
    pictured = layer_rows(Q, C, n_perm)
    by_word = layer_rows(Q, C[written], n_perm)
    return [{"layer": p["layer"], "n": p["n"],
             "share_written": w["top1"], "written_ci_low": w["ci_low"], "written_ci_high": w["ci_high"],
             "share_pictured": p["top1"], "pictured_ci_low": p["ci_low"], "pictured_ci_high": p["ci_high"],
             "p": w["p"]}
            for p, w in zip(pictured, by_word)]
