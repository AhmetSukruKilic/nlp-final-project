"""Vocabulary loading and validation. See SPEC.md sections 5 and 6.2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Vocab:
    lang: str
    words: tuple[str, ...]  # canonical order = embedding row order
    pairs: dict[str, tuple[tuple[str, str], ...]]
    categories: dict[str, tuple[str, ...]]
    decoys: dict[str, tuple[str, ...]]
    pseudowords: tuple[str, ...]
    translations: dict[str, str]

    def index(self) -> dict[str, int]:
        return {w: i for i, w in enumerate(self.words)}


def _canonical_order(
    pairs: dict[str, tuple[tuple[str, str], ...]],
    categories: dict[str, tuple[str, ...]],
    decoys: dict[str, tuple[str, ...]],
    pseudowords: tuple[str, ...],
) -> tuple[str, ...]:
    words: list[str] = []
    for pair_list in pairs.values():
        for a, b in pair_list:
            words.append(a)
            words.append(b)
    for cat_words in categories.values():
        words.extend(cat_words)
    for decoy_words in decoys.values():
        words.extend(decoy_words)
    words.extend(pseudowords)
    return tuple(words)


def load_vocab(path: Path) -> Vocab:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    pairs = {
        rel: tuple((a, b) for a, b in rows)
        for rel, rows in raw.get("pairs", {}).items()
    }
    categories = {cat: tuple(words) for cat, words in raw.get("categories", {}).items()}
    decoys = {cat: tuple(words) for cat, words in raw.get("decoys", {}).items()}
    pseudowords = tuple(raw.get("pseudowords", []))
    translations = dict(raw.get("translations", {}))

    words = _canonical_order(pairs, categories, decoys, pseudowords)

    vocab = Vocab(
        lang=raw["lang"],
        words=words,
        pairs=pairs,
        categories=categories,
        decoys=decoys,
        pseudowords=pseudowords,
        translations=translations,
    )
    validate_vocab(vocab)
    return vocab


def validate_vocab(v: Vocab) -> None:
    if len(v.words) != len(set(v.words)):
        seen: dict[str, int] = {}
        dupes = []
        for w in v.words:
            seen[w] = seen.get(w, 0) + 1
        dupes = [w for w, n in seen.items() if n > 1]
        raise ValueError(f"vocab {v.lang}: duplicate words across lists: {dupes}")

    for w in v.words:
        if not isinstance(w, str) or len(w) == 0:
            raise ValueError(f"vocab {v.lang}: empty or non-string entry: {w!r}")

    decoy_keys = set(v.decoys.keys())
    category_keys = set(v.categories.keys())
    if not decoy_keys.issubset(category_keys):
        raise ValueError(
            f"vocab {v.lang}: decoy keys {decoy_keys - category_keys} are not category keys"
        )

    dict_path = Path("/usr/share/dict/words")
    if v.pseudowords and dict_path.exists():
        real_words = {line.strip().lower() for line in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()}
        hits = [w for w in v.pseudowords if w.lower() in real_words]
        if hits:
            raise ValueError(
                f"vocab {v.lang}: pseudowords found in system dictionary, replace them: {hits}"
            )
