"""Cross-language agreement of outputs (SPEC section X, ADR-XL02): for one output, one array per language,
row i = concept i in every language. Are the 7 language versions of a concept close to each other?

    pair_rows        both directions of the 21 language pairs: rank-1 share, gap, p, cosines
    pair_rows_cross  one route of A against another route of B (pixels_text), 42 ordered rows
    lookalike_rows   the same split by whether the two words look alike (ADR-XL03)
    agreement_rows   categorical outputs (replies, labels): how often two languages give the same one
    best_layer       the Qwen LM layer that gets a heatmap besides layer 36 (ADR-XL04)
    plot_heatmap     7x7: query language A (rows) against candidate language B (columns)

The ranking is `src.vlm.layer_rows`, called not copied. No model here: every family script calls this.
"""

from __future__ import annotations

import itertools
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.compare import bootstrap_ci, correct_ranks, similarity
from src.config import LANG_NAMES, N_BOOT, SEED
from src.spelling import spelling_similarity
from src.vlm import N_PERM_LAYER, layer_rows

LANGS = tuple(LANG_NAMES)                        # en, es, fr, ru, ar, ja, zh
PAIRS = tuple(itertools.combinations(LANGS, 2))  # 21 unordered pairs, the earlier language first
LOOKALIKE_PAIRS = (("en", "es"), ("en", "fr"), ("es", "fr"), ("ja", "zh"))  # same script family (ADR-XL03)
# No shared letters (ADR-XL03, ADR-XL10). Stored as (lang, "en"); each stands for both directions, so 8
# ordered rows. In PAIRS and in pair_rows' output the same pair is ("en", lang): match on the set of the two.
CLEAN_PAIRS = (("ru", "en"), ("ar", "en"), ("ja", "en"), ("zh", "en"))
COGNATE = 0.5  # same threshold as scripts/run_core.py:39: spelling similarity at or above it = "look-alike"
# Columns of every tidy CSV, in order (ADR-XL02). pair_rows fills lang_a onwards (and layer); the family
# script adds output, model, route, readout, stage.
COLUMNS = ("output", "model", "route", "readout", "stage", "layer", "lang_a", "lang_b", "n", "cos_same",
           "cos_diff", "cos_same_raw", "cos_diff_raw", "gap", "top1", "ci_low", "ci_high", "median_rank", "p")
AGREEMENT_COLUMNS = ("lang_a", "lang_b", "n", "same", "ci_low", "ci_high", "chance_same", "p", "both_correct")


def _layers(X) -> tuple[np.ndarray, bool]:
    """(n, D) -> (n, 1, D); (n, layers, D) unchanged. Also returns whether the input had layers."""
    X = np.asarray(X)
    if X.ndim == 2:
        return X[:, None, :], False
    if X.ndim == 3:
        return X, True
    raise ValueError(f"need (n, D) or (n, layers, D), got shape {X.shape}")


def _check_langs(*dicts: dict) -> None:
    for d in dicts:
        unknown = [k for k in d if k not in LANGS]
        if unknown:
            raise ValueError(f"keys must be languages {LANGS}, got {unknown}; pass photos as `against`")


def _cosines(q: np.ndarray, c: np.ndarray, centered_nan: bool) -> dict:
    """Mean diagonal and mean off-diagonal cosine of one layer, centered and raw."""
    out = {}
    for suffix, centered in (("", True), ("_raw", False)):
        if centered and centered_nan:
            out[f"cos_same{suffix}"] = out[f"cos_diff{suffix}"] = float("nan")
            continue
        S = similarity(q, c, centered=centered)
        n = len(S)
        out[f"cos_same{suffix}"] = float(np.trace(S) / n)
        out[f"cos_diff{suffix}"] = float((S.sum() - np.trace(S)) / (n * (n - 1)))
    return out


def _row(lang_a: str, lang_b: str, scores: dict, cos: dict, has_layers: bool) -> dict:
    """One row in COLUMNS order (lang_a onwards). layer is None for (n, D) input (ADR-XL09)."""
    row = {"layer": scores["layer"] if has_layers else None, "lang_a": lang_a, "lang_b": lang_b,
           "n": scores["n"], **cos}
    row.update({k: scores[k] for k in ("gap", "top1", "ci_low", "ci_high", "median_rank", "p")})
    return row


def _directed_rows(lang_a: str, lang_b: str, Q: np.ndarray, C: np.ndarray, has_layers: bool) -> list[dict]:
    """Queries Q of lang_a ranked against candidates C of lang_b, one row per layer."""
    rows = []
    for scores in layer_rows(Q, C):
        layer = scores["layer"]
        cos = _cosines(Q[:, layer], C[:, layer], centered_nan=np.isnan(scores["top1"]))
        rows.append(_row(lang_a, lang_b, scores, cos, has_layers))
    return rows


def pair_rows(E: dict[str, np.ndarray], against: np.ndarray | None = None) -> list[dict]:
    """E: language -> (n, D) or (n, layers, D), all the same shape, row i = concept i. Keys must be in
    LANGS; any subset works, the pairs are those of PAIRS with both languages present.

    Returns one dict per pair, layer and direction (21 pairs x 2 directions = 42 rows per layer for all 7
    languages), keys in COLUMNS order from `layer`: layer, lang_a (queries), lang_b (candidates), n,
    cos_same, cos_diff (mean diagonal and off-diagonal of the centered cosine), cos_same_raw, cos_diff_raw
    (uncentered), then gap, top1, ci_low, ci_high, median_rank, p from `src.vlm.layer_rows` unchanged.
    (n, D) input is scored as (n, 1, D) and gets layer None (ADR-XL09: layer only for LM and state).
    A layer where a set does not vary keeps layer_rows' NaN scores, and its centered cosines are NaN.
    The two directions of a pair share their cosine columns; top1 and median_rank differ.

    against: (n, D) or (n, layers, D) like E. Adds one direction per language after the pair rows:
    E[lang] ranked against it, lang_b = "photo"."""
    _check_langs(E)
    X = {lang: _layers(E[lang]) for lang in LANGS if lang in E}
    rows = []
    for a, b in PAIRS:
        if a not in X or b not in X:
            continue
        (A, has_layers), (B, _) = X[a], X[b]
        for ab, ba in zip(layer_rows(A, B), layer_rows(B, A)):
            layer = ab["layer"]
            cos = _cosines(A[:, layer], B[:, layer], centered_nan=np.isnan(ab["top1"]))
            rows += [_row(a, b, ab, cos, has_layers), _row(b, a, ba, cos, has_layers)]
    if against is not None:
        P, _ = _layers(against)
        for lang, (A, has_layers) in X.items():
            rows += _directed_rows(lang, "photo", A, P, has_layers)
    return rows


def pair_rows_cross(Q: dict, C: dict) -> list[dict]:
    """Q, C: language -> (n, D) or (n, layers, D), one route each (pixels_text: Q = word images, C = typed
    words). Row (A, B) ranks Q[A] against C[B], for A != B with A in Q and B in C: all 42 ordered rows
    per layer for 7 languages, ordered as PAIRS with A -> B before B -> A. Same keys as pair_rows. The
    cosine columns belong to each direction (Q[A] vs C[B] is not Q[B] vs C[A])."""
    _check_langs(Q, C)
    XQ = {lang: _layers(Q[lang]) for lang in LANGS if lang in Q}
    XC = {lang: _layers(C[lang]) for lang in LANGS if lang in C}
    rows = []
    for a, b in PAIRS:
        for qa, cb in ((a, b), (b, a)):
            if qa in XQ and cb in XC:
                (A, has_layers), (B, _) = XQ[qa], XC[cb]
                rows += _directed_rows(qa, cb, A, B, has_layers)
    return rows


def lookalike_rows(E: dict, words: dict[str, list[str]]) -> list[dict]:
    """E as in pair_rows; words: language -> its n words in concept order (the translations).

    For each pair in LOOKALIKE_PAIRS with both languages in E and words, a concept is "look-alike" when
    spelling_similarity(word_a, word_b) >= COGNATE, else "not". One row per pair and group: lang_a, lang_b,
    group, n (concepts in the group), top1_ab (share of the group's A words whose own concept is rank 1
    among all n of B), top1_ba (the other direction), cos_same (mean centered cosine of the group's
    matching pairs). NaN for an empty group or a layer where a set does not vary. For (n, layers, D)
    input one row set per layer, with `layer` first; (n, D) input has no layer key."""
    _check_langs(E)
    rows = []
    for a, b in LOOKALIKE_PAIRS:
        if a not in E or b not in E or a not in words or b not in words:
            continue
        (A, has_layers), (B, _) = _layers(E[a]), _layers(E[b])
        if A.shape != B.shape or not len(words[a]) == len(words[b]) == len(A):
            raise ValueError(f"{a}-{b}: arrays {A.shape}, {B.shape} and {len(words[a])}, {len(words[b])} words")
        like = np.array([spelling_similarity(wa, wb) for wa, wb in zip(words[a], words[b])]) >= COGNATE
        for layer in range(A.shape[1]):
            q, c = A[:, layer], B[:, layer]
            flat = min(np.ptp(q, axis=0).max(), np.ptp(c, axis=0).max()) == 0  # as layer_rows: no ranking
            if not flat:
                S = similarity(q, c)
                hit_ab, hit_ba, same = correct_ranks(S) == 1, correct_ranks(S.T) == 1, np.diag(S)
            for group, mask in (("look-alike", like), ("not", ~like)):
                ok = mask.any() and not flat
                row = {"layer": layer} if has_layers else {}
                row.update({"lang_a": a, "lang_b": b, "group": group, "n": int(mask.sum()),
                            "top1_ab": float(hit_ab[mask].mean()) if ok else float("nan"),
                            "top1_ba": float(hit_ba[mask].mean()) if ok else float("nan"),
                            "cos_same": float(same[mask].mean()) if ok else float("nan")})
                rows.append(row)
    return rows


def _empty(v) -> bool:
    """No answer: "", None or a float NaN."""
    return v is None or (isinstance(v, str) and v == "") or (isinstance(v, float) and v != v)


def agreement_rows(outputs: dict[str, Sequence], correct: dict[str, np.ndarray] | None, n_perm=N_PERM_LAYER,
                   seed=SEED) -> list[dict]:
    """outputs: language -> n categorical outputs in concept order (normalized replies, or labels);
    correct: language -> n booleans (output i is right for concept i), or None.

    One row per pair of PAIRS with both languages present (agreement is symmetric), keys AGREEMENT_COLUMNS:
    lang_a, lang_b, n, same (share of concepts where the two outputs are equal), ci_low, ci_high (bootstrap
    over concepts, N_BOOT, seed), chance_same (mean `same` when B's concepts are shuffled, n_perm times),
    p (share of shuffles with same >= observed, (1 + ge) / (1 + n_perm)), both_correct (share where both
    are correct; NaN without `correct`). Each row draws its shuffles from a fresh
    np.random.default_rng(seed), as permutation_pvalue does.

    An empty output ("", None, or a float NaN as pandas reads an empty CSV cell) is no answer (ADR-XL13):
    it never agrees, not even with another empty one, in `same` and in every shuffle. n stays the number
    of concepts, so an empty output counts as a disagreement. 0 and other integer labels are answers."""
    _check_langs(outputs)
    rows = []
    for a, b in PAIRS:
        if a not in outputs or b not in outputs:
            continue
        out_a, out_b = list(outputs[a]), list(outputs[b])
        n = len(out_a)
        if n == 0 or len(out_b) != n:
            raise ValueError(f"{a}-{b}: need equal non-empty lengths, got {len(out_a)} and {len(out_b)}")
        code = {v: i for i, v in enumerate(dict.fromkeys(v for v in out_a + out_b if not _empty(v)))}
        # empty outputs get -1 in A and -2 in B: they match nothing, not even each other (ADR-XL13)
        ca = np.array([-1 if _empty(v) else code[v] for v in out_a])
        cb = np.array([-2 if _empty(v) else code[v] for v in out_b])
        hits = ca == cb
        obs = int(hits.sum())
        rng = np.random.default_rng(seed)
        shuffled = np.array([int((ca == cb[rng.permutation(n)]).sum()) for _ in range(n_perm)])
        low, high = bootstrap_ci(hits, N_BOOT, seed)
        both = float("nan")
        if correct is not None:
            both = float((np.asarray(correct[a], dtype=bool) & np.asarray(correct[b], dtype=bool)).mean())
        rows.append({"lang_a": a, "lang_b": b, "n": n, "same": obs / n, "ci_low": low, "ci_high": high,
                     "chance_same": float(shuffled.mean() / n), "p": (1 + int((shuffled >= obs).sum())) / (1 + n_perm),
                     "both_correct": both})
    return rows


def normalize_reply(text: str) -> str:
    """Lower-case, strip, drop punctuation, drop one leading "a ", "an " or "the " (ADR-XL05).
    "The dog." -> "dog"; "狗。" -> "狗"."""
    text = "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith("P")).strip()
    for article in ("a ", "an ", "the "):
        if text.startswith(article):
            return text[len(article):].strip()
    return text


def best_layer(rows: pd.DataFrame) -> int:
    """ADR-XL04: the layer with the highest mean top1 over the 42 ordered rows of route pixels, readout
    last; the earliest layer on a tie. rows: pair_rows output with a layer column, for example C04's CSV.
    Keeps route == "pixels", readout == "last" and stage == "LM" where those columns exist, drops the
    photo rows and rows without a layer. A layer with a NaN top1 in any row has no mean and is skipped."""
    df = rows[rows["lang_b"].isin(LANGS) & rows["layer"].notna()]
    for col, value in (("route", "pixels"), ("readout", "last"), ("stage", "LM")):
        if col in df.columns:
            df = df[df[col] == value]
    g = df.groupby("layer")["top1"]
    means = g.mean().where(g.count() == g.size()).dropna()  # count() skips NaN, size() does not
    if means.empty:
        raise ValueError("no layer with a top1 for every row (route pixels, readout last)")
    return int(means.index[means >= means.max() - 1e-12].min())


def plot_heatmap(rows: pd.DataFrame, title: str, out_path) -> None:
    """rows: pair_rows output for one output, model, route, stage and layer (one row per ordered pair;
    photo rows are ignored). Writes a PNG with two 7x7 panels, rows = query language A, columns =
    candidate language B: top1 (A -> B, asymmetric) and centered gap (symmetric). Diagonal and missing
    pairs blank (grey)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    df = rows[rows["lang_a"].isin(LANGS) & rows["lang_b"].isin(LANGS)]
    if df.duplicated(["lang_a", "lang_b"]).any():
        raise ValueError("more than one row per language pair: pass one layer, route and stage")
    idx = {lang: i for i, lang in enumerate(LANGS)}
    M = {col: np.full((len(LANGS), len(LANGS)), np.nan) for col in ("top1", "gap")}
    for r in df.itertuples():
        for col in M:
            M[col][idx[r.lang_a], idx[r.lang_b]] = getattr(r, col)

    fig = Figure(figsize=(13, 5.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    lim = np.nanmax(np.abs(M["gap"])) if np.isfinite(M["gap"]).any() else 1.0
    chance = f"1/{int(df['n'].iloc[0])}" if len(df) else "1/n"
    # (column, colour map, limits, title, cell value above which the colour is dark enough for white text)
    panels = (("top1", "Reds", (0.0, 1.0), f"rank 1 share, A -> B (chance {chance})", lambda v: v > 0.6),
              ("gap", "RdBu_r", (-lim, lim), "centered gap (cos same - cos diff)", lambda v: abs(v) > 0.6 * lim))
    names = [LANG_NAMES[lang] for lang in LANGS]
    for ax, (col, cmap, (vmin, vmax), label, dark) in zip(axes, panels):
        ax.set_facecolor("#d9d9d9")  # NaN cells (the diagonal) show the face colour
        im = ax.imshow(M[col], cmap=cmap, vmin=vmin, vmax=vmax)
        for i, j in zip(*np.nonzero(np.isfinite(M[col]))):
            v = M[col][i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if dark(v) else "black")
        ax.set_xticks(range(len(LANGS)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(LANGS)), names)
        ax.set_xlabel("candidate language B")
        ax.set_ylabel("query language A")
        ax.set_title(label, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
