"""SSIM / radical visual controls and partial-Spearman analysis. See SPEC.md section 6.7.

Works for either language; zh is the primary use (SSIM + same_radical), en is the comparison
(SSIM only, no radicals).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from skimage.metrics import structural_similarity

from src.config import N_PERM, SEED
from src.evaluate import center, cosine_matrix, topk_neighbors
from src.render import render_clean_bitmap
from src.vocab import Vocab


def ssim_matrix(words: Sequence[str], font_path: Path, font_size: int) -> np.ndarray:
    bitmaps = [render_clean_bitmap(w, font_path, font_size) for w in words]
    n = len(words)
    S = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            val = structural_similarity(bitmaps[i], bitmaps[j], data_range=255)
            S[i, j] = S[j, i] = val
    return S


def load_radicals(unihan_path: Path, chars: Sequence[str]) -> dict[str, int]:
    """Parse Unihan_IRGSources.txt's kRSUnicode field: '<char> kRSUnicode <radical>.<strokes>[.<strokes>] ...'."""
    wanted = set(chars)
    out: dict[str, int] = {}
    path = Path(unihan_path)
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "\tkRSUnicode\t" not in line:
            continue
        cp_field, _, value = line.partition("\tkRSUnicode\t")
        if not cp_field.startswith("U+"):
            continue
        try:
            ch = chr(int(cp_field[2:], 16))
        except ValueError:
            continue
        if ch not in wanted:
            continue
        first_entry = value.strip().split()[0]
        radical_str = first_entry.split(".")[0].rstrip("'")
        try:
            out[ch] = int(radical_str)
        except ValueError:
            continue
    return out


def same_radical_matrix(words: Sequence[str], radicals: dict[str, int]) -> np.ndarray:
    n = len(words)
    M = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ri, rj = radicals.get(words[i]), radicals.get(words[j])
            if ri is not None and rj is not None and ri == rj:
                M[i, j] = 1
    return M


def relation_matrix(vocab: Vocab, words: Sequence[str], x_def: str) -> np.ndarray:
    """(N,N) int8: 1 = related under x_def, 0 = unrelated (both kept), -1 = excluded (other relation types)."""
    index = {w: i for i, w in enumerate(words)}
    n = len(words)
    M = np.full((n, n), -1, dtype=np.int8)

    related_pairs: set[tuple[int, int]] = set()

    def mark_pair(a_idx: int, b_idx: int) -> None:
        related_pairs.add((a_idx, b_idx))
        related_pairs.add((b_idx, a_idx))

    all_related: set[tuple[int, int]] = set()

    if x_def in ("synonym", "any_relation"):
        for a, b in vocab.pairs.get("synonym", []):
            if a in index and b in index:
                mark_pair(index[a], index[b])
    if x_def in ("antonym", "any_relation"):
        for a, b in vocab.pairs.get("antonym", []):
            if a in index and b in index:
                mark_pair(index[a], index[b])
    if x_def in ("same_category", "any_relation"):
        for members in vocab.categories.values():
            idxs = [index[w] for w in members if w in index]
            for a in idxs:
                for b in idxs:
                    if a != b:
                        mark_pair(a, b)

    for a, b in vocab.pairs.get("synonym", []):
        if a in index and b in index:
            all_related.add((index[a], index[b]))
            all_related.add((index[b], index[a]))
    for a, b in vocab.pairs.get("antonym", []):
        if a in index and b in index:
            all_related.add((index[a], index[b]))
            all_related.add((index[b], index[a]))
    for members in vocab.categories.values():
        idxs = [index[w] for w in members if w in index]
        for a in idxs:
            for b in idxs:
                if a != b:
                    all_related.add((a, b))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (i, j) in related_pairs:
                M[i, j] = 1
            elif (i, j) not in all_related:
                M[i, j] = 0
    return M


def partial_spearman(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None) -> float:
    rx = rankdata(x)
    ry = rankdata(y)
    if Z is None or Z.shape[1] == 0:
        return float(np.corrcoef(rx, ry)[0, 1])

    rz = np.column_stack([rankdata(Z[:, k]) for k in range(Z.shape[1])])
    design = np.column_stack([np.ones(len(rx)), rz])
    beta_x, *_ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, *_ = np.linalg.lstsq(design, ry, rcond=None)
    resid_x = rx - design @ beta_x
    resid_y = ry - design @ beta_y
    return float(np.corrcoef(resid_x, resid_y)[0, 1])


def mantel_partial_pvalue(
    Xm: np.ndarray,
    Ym: np.ndarray,
    Zms: list[np.ndarray],
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> float:
    """Permute word labels (rows+cols of Y jointly), X and Z fixed. Two-sided."""
    n = Xm.shape[0]
    iu = np.triu_indices(n, k=1)
    mask = Xm[iu] != -1
    x = Xm[iu][mask].astype(np.float64)
    Z = np.column_stack([Zm[iu][mask] for Zm in Zms]) if Zms else None

    def stat(y_full: np.ndarray) -> float:
        y = y_full[iu][mask]
        return partial_spearman(x, y, Z)

    obs = stat(Ym)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n)
        Yp = Ym[np.ix_(perm, perm)]
        null[i] = stat(Yp)
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + n_perm)
    return float(p)


def run_visual_control(emb_path: Path, vocab: Vocab, out_path: Path, unihan_path: Path | None) -> dict:
    data = np.load(emb_path)
    words = list(data["words"])
    assert words == list(vocab.words)

    keep_idx = [i for i, w in enumerate(words) if w not in vocab.pseudowords]
    words = [words[i] for i in keep_idx]
    direction = center(data["direction"])[keep_idx]

    if vocab.lang == "zh":
        font_path = Path(unihan_path).parent.parent / "fonts" / "NotoSansSC-Regular.otf"
        font_size = 160
    else:
        font_path = Path(unihan_path).parent.parent / "fonts" / "NotoSans-Regular.ttf" if unihan_path else None
        font_size = 52

    Ssim = ssim_matrix(words, font_path, font_size)

    radicals: dict[str, int] = {}
    Mradical = None
    if vocab.lang == "zh" and unihan_path is not None:
        radicals = load_radicals(unihan_path, words)
        if radicals:
            Mradical = same_radical_matrix(words, radicals)

    cos_full = cosine_matrix(direction)
    cos_full[cos_full == -np.inf] = 1.0  # diagonal unused (excluded by relation_matrix's i==j)

    nbrs = topk_neighbors(cosine_matrix(direction))
    mutual_top10 = np.zeros_like(cos_full)
    n = len(words)
    for i in range(n):
        for j in nbrs[i]:
            mutual_top10[i, j] = 1
            mutual_top10[j, i] = 1

    x_defs = ["any_relation", "synonym", "antonym", "same_category"]
    if vocab.lang == "en":
        x_defs += ["singular_plural", "country_capital", "one_edit"]

    control_sets: list[list[str]] = [[]]
    control_sets.append(["ssim"])
    if Mradical is not None:
        control_sets.append(["same_radical"])
        control_sets.append(["ssim", "same_radical"])

    rows = []
    for x_def in x_defs:
        Xm = relation_matrix(vocab, words, x_def)
        for y_def, Ym in (("cosine", cos_full), ("mutual_top10", mutual_top10)):
            for controls in control_sets:
                Zms = []
                if "ssim" in controls:
                    Zms.append(Ssim)
                if "same_radical" in controls:
                    Zms.append(Mradical)

                iu = np.triu_indices(n, k=1)
                mask = Xm[iu] != -1
                x = Xm[iu][mask].astype(np.float64)
                y = Ym[iu][mask].astype(np.float64)
                Z = np.column_stack([Zm[iu][mask] for Zm in Zms]) if Zms else None

                r_xy = partial_spearman(x, y, None)
                r_xy_given_z = partial_spearman(x, y, Z) if Z is not None else r_xy
                r_xz = partial_spearman(x, Ssim[iu][mask].astype(np.float64), None)
                r_yz = partial_spearman(y, Ssim[iu][mask].astype(np.float64), None)
                p_perm = mantel_partial_pvalue(Xm, Ym, Zms) if Zms else mantel_partial_pvalue(Xm, Ym, [])

                rows.append(
                    dict(
                        x_def=x_def,
                        y_def=y_def,
                        controls=controls,
                        n_pairs=int(mask.sum()),
                        r_xy=r_xy,
                        r_xz=r_xz,
                        r_yz=r_yz,
                        r_xy_given_z=r_xy_given_z,
                        p_perm=p_perm,
                    )
                )

    result = {
        "model": emb_path.stem,
        "lang": vocab.lang,
        "variant": "centered",
        "n_words": len(words),
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
