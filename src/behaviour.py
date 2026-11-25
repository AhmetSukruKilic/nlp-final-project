"""Behaviour against representation (SPEC V+3): does the model name what its last layer retrieves?

The reply to "what is shown" is scored against every name of the concept (ImageNet synonyms and the
word in each language), then set beside the rank-1 hit of the same input at the last layer.
"""

from __future__ import annotations

import re

import numpy as np

# Scripts without spaces between words: a name inside a longer reply is matched as a substring.
_NO_SPACES = re.compile(r"[؀-ۿ぀-ヿ㐀-鿿]")


def names_of(class_name: str, translations: list[str]) -> list[str]:
    """ImageNet synonyms (comma-separated) then the translations, lower-case, in order, no duplicates."""
    out = []
    for n in [s.strip() for s in class_name.split(",")] + [t.strip() for t in translations]:
        n = n.lower()
        if n and n not in out:
            out.append(n)
    return out


def is_correct(reply: str, names: list[str]) -> bool:
    """True if the reply contains one of the names: as a whole word (s or es plural allowed), or as a
    substring for Han, kana and Arabic."""
    text = reply.lower().strip()
    if not text:
        return False
    for name in names:
        if _NO_SPACES.search(name):
            if name in text:
                return True
        elif re.search(rf"(?<!\w){re.escape(name)}(?:s|es)?(?!\w)", text):
            return True
    return False


def summarize(correct: np.ndarray, hit: np.ndarray) -> dict:
    """2x2 of named correctly against rank-1 hit, with Fisher's exact p (two-sided)."""
    from scipy.stats import fisher_exact

    correct, hit = np.asarray(correct, dtype=bool), np.asarray(hit, dtype=bool)
    if correct.ndim != 1 or correct.shape != hit.shape or len(correct) == 0:
        raise ValueError(f"need two non-empty 1-D arrays of equal length, got {correct.shape} and {hit.shape}")
    both, only_c = int((correct & hit).sum()), int((correct & ~hit).sum())
    only_h, neither = int((~correct & hit).sum()), int((~correct & ~hit).sum())
    p = fisher_exact([[both, only_c], [only_h, neither]]).pvalue
    return {"n": len(correct), "correct": float(correct.mean()), "hit_rank1": float(hit.mean()),
            "both": both, "only_correct": only_c, "only_hit": only_h, "neither": neither,
            "agreement": (both + neither) / len(correct), "p": float(p)}
