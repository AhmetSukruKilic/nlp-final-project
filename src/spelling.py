"""How much does a translated word look like the English name? Used to separate reading from spelling overlap."""

from __future__ import annotations

import unicodedata


def plain(word: str) -> str:
    """Lowercase, accents and non-letters removed: "Château" -> "chateau"."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    return "".join(ch for ch in decomposed if ch.isalpha() and not unicodedata.combining(ch))


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def spelling_similarity(word: str, english: str) -> float:
    """1 - edit distance / longer length, on accent-stripped letters. 1.0 = same spelling, 0.0 = nothing shared.
    Words in another script share no letters with English, so they score near 0."""
    a, b = plain(word), plain(english)
    if not a or not b:
        raise ValueError("both words need at least one letter")
    return 1 - edit_distance(a, b) / max(len(a), len(b))
