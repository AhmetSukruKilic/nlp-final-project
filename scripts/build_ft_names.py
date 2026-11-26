"""Training class names in es, ru, ar (Q05, ADR-QL05, ADR-QL06, ADR-QL19, ADR-QL20: LLM for every name).

    python -m scripts.build_ft_names --limit 20   # dry run: first 20 LLM classes per language, prints them, writes nothing
    python -m scripts.build_ft_names              # every train and dev class; writes data/finetune/names.tsv

Needs data/finetune/split.tsv (Q03), the MUSE en-{es,ru,ar} dictionaries in .downloads/muse/ (downloaded on
first run) and NLP_LLM_API_KEY in .env (src/llm, Q04). LLM replies are cached in cache/llm.sqlite, so a
rerun is free and writes the same file. Prints counts per language and source, leak drops and the spend.
"""

from __future__ import annotations

import argparse
import csv
import urllib.request

from src.concepts import load_translations
from src.config import DATA_DIR, DOWNLOAD_DIR, LANG_NAMES
from src.ft_names import LANGS, apply_leak_rule, batches, load_muse, messages, muse_lookup, reply_schema
from src.llm import LLMClient

SPLIT_PATH = DATA_DIR / "finetune" / "split.tsv"
NAMES_PATH = DATA_DIR / "finetune" / "names.tsv"
MUSE_URL = "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-{lang}.txt"
COLUMNS = (["imagenet_index", "english"] + list(LANGS) + [f"source_{l}" for l in LANGS]
           + [f"muse_{l}" for l in LANGS])  # muse_*: MUSE's word, a cross-check only (ADR-QL20)


def muse_path(lang: str):
    path = DOWNLOAD_DIR / "muse" / f"en-{lang}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MUSE_URL.format(lang=lang), path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="dry run on the first N LLM classes per language")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(SPLIT_PATH, encoding="utf-8"), delimiter="\t"))
    client = LLMClient(stage="translate")
    names = {l: {} for l in LANGS}
    source = {l: {} for l in LANGS}
    muse_word = {l: {} for l in LANGS}
    for lang in LANGS:
        muse = load_muse(muse_path(lang))
        # ADR-QL20: every class goes to the LLM with all its synonyms. MUSE sees only the bare English word
        # and picked wrong senses ("safe" -> безопасно, "file" -> ملف), so it is kept only as a cross-check.
        for r in rows:
            muse_word[lang][int(r["imagenet_index"])] = muse_lookup(muse, r["english"]) or ""
        llm_rows = list(rows)
        if args.limit:
            llm_rows = llm_rows[:args.limit]
        for batch in batches(llm_rows):
            schema = reply_schema([int(r["imagenet_index"]) for r in batch], lang)
            reply = client.complete(messages(LANG_NAMES[lang], batch), schema=schema)
            for t in reply.translations:
                names[lang][t.imagenet_index], source[lang][t.imagenet_index] = t.name.strip(), "llm"
        if args.limit:
            print(f"--- {lang}: {len(llm_rows)} LLM names")
            by = {int(r["imagenet_index"]): r for r in llm_rows}
            for idx in sorted(by):
                print(f"  {idx:4d} {by[idx]['class_name'][:60]:60s} -> {names[lang][idx]}")
    if args.limit:
        print(f"dry run: nothing written; spend so far {client.ledger.spent_hkd():.4f} HKD")
        return

    dropped = {}
    for lang in LANGS:
        test = set(load_translations(lang).values())
        names[lang], dropped[lang] = apply_leak_rule(names[lang], test)
    NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NAMES_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            idx = int(r["imagenet_index"])
            w.writerow([idx, r["english"]] + [names[l].get(idx, "") for l in LANGS]
                       + [source[l].get(idx, "") if names[l].get(idx) else "" for l in LANGS]
                       + [muse_word[l].get(idx, "") for l in LANGS])
    for lang in LANGS:
        n = sum(bool(names[lang].get(int(r["imagenet_index"]))) for r in rows)
        both = [int(r["imagenet_index"]) for r in rows if muse_word[lang].get(int(r["imagenet_index"]))]
        agree = sum(muse_word[lang][i].casefold() == names[lang].get(i, "").casefold() for i in both)
        print(f"{lang}: {n}/{len(rows)} named by the LLM; MUSE cross-check: {agree}/{len(both)} identical; "
              f"leak-dropped {len(dropped[lang])}: {dropped[lang]}")
    print(f"spend {client.ledger.spent_hkd():.4f} HKD -> {NAMES_PATH}")


if __name__ == "__main__":
    main()
