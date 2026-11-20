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

from src.config import FONTS, N_PERM, SEED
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
    """(N,N) int8: 1 = related under x_def, 0 = fully unrelated, -1 = excluded (diagonal, or related
    under some other relation type).

    any_relation = synonym, antonym or same category (SPEC 6.7). A single relation keeps that
    relation's pairs plus fully unrelated pairs. "Fully unrelated" means no pair relation of any
    type in the vocab (incl. en singular_plural, country_capital, one_edit) and no shared category.
    """
    index = {w: i for i, w in enumerate(words)}
    n = len(words)

    def pair_set(relations: Sequence[str]) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for rel in relations:
            for a, b in vocab.pairs.get(rel, ()):
                if a in index and b in index:
                    out.add((index[a], index[b]))
                    out.add((index[b], index[a]))
        return out

    def category_set() -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for members in vocab.categories.values():
            idxs = [index[w] for w in members if w in index]
            out.update((a, b) for a in idxs for b in idxs if a != b)
        return out

    if x_def == "any_relation":
        related = pair_set(["synonym", "antonym"]) | category_set()
    elif x_def == "same_category":
        related = category_set()
    elif x_def in vocab.pairs:
        related = pair_set([x_def])
    else:
        raise ValueError(f"unknown x_def for {vocab.lang}: {x_def}")

    all_related = pair_set(list(vocab.pairs)) | category_set()

    M = np.zeros((n, n), dtype=np.int8)
    for i, j in all_related:
        M[i, j] = -1
    for i, j in related:
        M[i, j] = 1
    np.fill_diagonal(M, -1)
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


def _make_partial_stat(x: np.ndarray, Z: np.ndarray | None):
    """Return f(y) = partial Spearman r(x, y | Z) with X and Z fixed, precomputing what does not
    depend on y. Equivalent to partial_spearman(x, y, Z)."""
    n = len(x)
    cols = [np.ones(n)]
    if Z is not None:
        cols += [rankdata(Z[:, k]) for k in range(Z.shape[1])]
    Q, _ = np.linalg.qr(np.column_stack(cols))
    rx = rankdata(x)
    ex = rx - Q @ (Q.T @ rx)
    ex_norm = np.linalg.norm(ex)

    def stat(y: np.ndarray) -> float:
        ry = rankdata(y)
        ey = ry - Q @ (Q.T @ ry)
        denom = ex_norm * np.linalg.norm(ey)
        return float(ex @ ey / denom) if denom > 0 else float("nan")

    return stat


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
    rows, cols = iu[0][mask], iu[1][mask]
    x = Xm[rows, cols].astype(np.float64)
    Z = np.column_stack([Zm[rows, cols] for Zm in Zms]).astype(np.float64) if Zms else None
    stat = _make_partial_stat(x, Z)

    obs = stat(Ym[rows, cols])
    if not np.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n)
        null[i] = stat(Ym[perm[rows], perm[cols]])
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + n_perm)
    return float(p)


def run_visual_control(
    emb_path: Path, vocab: Vocab, out_path: Path, unihan_path: Path | None, n_perm: int = N_PERM
) -> dict:
    data = np.load(emb_path)
    words = list(data["words"])
    assert words == list(vocab.words)

    keep_idx = [i for i, w in enumerate(words) if w not in vocab.pseudowords]
    words = [words[i] for i in keep_idx]
    direction = center(data["direction"])[keep_idx]

    font_path = FONTS[vocab.lang][0]  # sans font of the language
    font_size = 160 if vocab.lang == "zh" else 52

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
    x_defs += [rel for rel in vocab.pairs if rel not in x_defs]  # en: singular_plural, country_capital, one_edit

    # Length control (en): negative absolute length difference, so larger = more similar. The paper
    # controls for word length in all its permutation tests; SSIM alone does not capture length.
    lengths = np.array([len(w) for w in words], dtype=np.float64)
    Mlength = -np.abs(lengths[:, None] - lengths[None, :]) if lengths.min() < lengths.max() else None

    available = {"ssim": Ssim}
    if Mlength is not None:
        available["length"] = Mlength
    if Mradical is not None:
        available["same_radical"] = Mradical
    # none, each control alone, and all controls together (the headline row)
    control_sets: list[list[str]] = [[]] + [[k] for k in available]
    if len(available) > 1:
        control_sets.append(list(available))

    rows = []
    for x_def in x_defs:
        Xm = relation_matrix(vocab, words, x_def)
        for y_def, Ym in (("cosine", cos_full), ("mutual_top10", mutual_top10)):
            for controls in control_sets:
                Zms = [available[c] for c in controls]

                iu = np.triu_indices(n, k=1)
                mask = Xm[iu] != -1
                x = Xm[iu][mask].astype(np.float64)
                y = Ym[iu][mask].astype(np.float64)
                Z = np.column_stack([Zm[iu][mask] for Zm in Zms]) if Zms else None

                r_xy = partial_spearman(x, y, None)
                r_xy_given_z = partial_spearman(x, y, Z) if Z is not None else r_xy
                r_xz = partial_spearman(x, Ssim[iu][mask].astype(np.float64), None)
                r_yz = partial_spearman(y, Ssim[iu][mask].astype(np.float64), None)
                p_perm = mantel_partial_pvalue(Xm, Ym, Zms, n_perm=n_perm)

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
        "model": Path(emb_path).stem.rsplit("_", 1)[0],
        "radical_control": "used" if Mradical is not None else "skipped (no Unihan file)" if vocab.lang == "zh" else "n/a",
        "lang": vocab.lang,
        "variant": "centered",
        "n_words": len(words),
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
