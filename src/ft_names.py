"""Training class names in es, ru, ar for the LoRA fine-tune (Q05, ADR-QL05, ADR-QL06, ADR-QL19).

MUSE when the English name is one word and MUSE lists it (first target that is not the English word
itself; en-ar starts with identity pairs such as "the the"). Every other class goes to the course LLM
gateway with all its ImageNet synonyms, so the sense is fixed (crane the bird vs crane the machine).
A cell equal (case-folded) to a test word of the same language is blanked: the fine-tune must never see a
test word (ADR-QL05). No native-speaker check (ADR-QL19).
"""

from __future__ import annotations

import re

import json
from pathlib import Path

from pydantic import BaseModel, model_validator

LANGS = ("es", "ru", "ar")
BATCH = 20
SYSTEM = ("You translate ImageNet class names into {language}. Give the common everyday name a native speaker "
          "would use, singular, no article. Answer with JSON only: "
          '{{"translations": [{{"imagenet_index": <int>, "name": <str>}}]}}')


class Item(BaseModel):
    imagenet_index: int
    name: str


class Reply(BaseModel):
    translations: list[Item]


NON_LATIN = ("ru", "ar")  # scripts with no Latin letters: a Latin letter in a name is a broken reply


def reply_schema(indices: list[int], lang: str | None = None) -> type[Reply]:
    """A Reply model that also rejects a reply missing, adding or repeating an index of this batch, and,
    for Russian and Arabic, a name containing a Latin letter (seen in a dry run: "السلمander الناري")."""
    want = sorted(indices)

    class BatchReply(Reply):
        @model_validator(mode="after")
        def _same_indices(self):
            got = sorted(t.imagenet_index for t in self.translations)
            if got != want:
                raise ValueError(f"expected indices {want}, got {got}")
            if any(not t.name.strip() for t in self.translations):
                raise ValueError("empty name")
            if lang in NON_LATIN:
                mixed = [t.imagenet_index for t in self.translations if re.search(r"[A-Za-z]", t.name)]
                if mixed:
                    raise ValueError(f"names for indices {mixed} contain Latin letters; write them only in the "
                                     f"{lang} script")
            return self

    return BatchReply


def load_muse(path: str | Path) -> dict[str, list[str]]:
    """MUSE dictionary file -> {source word: [targets in file order]}. Lines are `source target`
    separated by a space or a tab."""
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            out.setdefault(parts[0], []).append(parts[1])
    return out


def muse_lookup(muse: dict[str, list[str]], english: str) -> str | None:
    """MUSE's first target for a one-word English name, skipping targets equal to the English word.
    None for a multi-word name, an unlisted word, or a word MUSE only maps to itself."""
    word = english.strip().lower()
    if not word or any(ch in word for ch in " -_'"):
        return None
    for target in muse.get(word, []):
        if target.lower() != word:
            return target
    return None


def apply_leak_rule(names: dict[int, str], test_words: set[str]) -> tuple[dict[int, str], list[int]]:
    """Blank every name whose case-folded value equals a case-folded test word. Returns the new names and
    the blanked indices, in index order."""
    test = {w.casefold() for w in test_words}
    out, dropped = {}, []
    for idx in sorted(names):
        if names[idx] and names[idx].strip().casefold() in test:
            out[idx] = ""
            dropped.append(idx)
        else:
            out[idx] = names[idx]
    return out, dropped


def messages(language: str, batch: list[dict]) -> list[dict]:
    """Chat messages for one LLM batch: rows with `imagenet_index` and `class_name` (all synonyms)."""
    items = [{"imagenet_index": int(r["imagenet_index"]), "synonyms": r["class_name"]} for r in batch]
    return [{"role": "system", "content": SYSTEM.format(language=language)},
            {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]


def batches(rows: list[dict], size: int = BATCH) -> list[list[dict]]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]
