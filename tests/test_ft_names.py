import json

import pytest
from pydantic import ValidationError

from src.ft_names import apply_leak_rule, batches, load_muse, messages, muse_lookup, reply_schema

MUSE = {"goldfish": ["pez", "carpa"], "the": ["the", "ال"], "crane": ["grulla"]}


def test_muse_used_for_a_one_word_name_it_lists():
    assert muse_lookup(MUSE, "Goldfish") == "pez"          # first target, case-insensitive source


def test_multi_word_or_unlisted_names_go_to_the_llm():
    assert muse_lookup(MUSE, "great white shark") is None
    assert muse_lookup(MUSE, "jack-o'-lantern") is None
    assert muse_lookup(MUSE, "tench") is None


def test_identity_pairs_are_skipped():
    assert muse_lookup(MUSE, "the") == "ال"
    assert muse_lookup({"radio": ["radio"]}, "radio") is None


def test_load_muse_reads_space_and_tab_separated_lines(tmp_path):
    p = tmp_path / "en-xx.txt"
    p.write_text("cat gato\ncat\tminino\nbroken line here\n", encoding="utf-8")
    assert load_muse(p) == {"cat": ["gato", "minino"]}


def test_leak_rule_blanks_exact_casefolded_match_and_keeps_near_match():
    names = {1: "Acordeón", 2: "acordeones", 3: "pez"}
    out, dropped = apply_leak_rule(names, {"acordeón"})
    assert out == {1: "", 2: "acordeones", 3: "pez"} and dropped == [1]


def test_batches_of_twenty_and_prompt_carries_all_synonyms():
    rows = [{"imagenet_index": i, "class_name": f"name {i}, other {i}"} for i in range(45)]
    b = batches(rows)
    assert [len(x) for x in b] == [20, 20, 5]
    msg = messages("Spanish", b[0][:2])
    assert "Spanish" in msg[0]["content"]
    assert json.loads(msg[1]["content"])[1] == {"imagenet_index": 1, "synonyms": "name 1, other 1"}


def test_schema_rejects_a_reply_missing_an_index():
    schema = reply_schema([5, 7])
    ok = schema.model_validate({"translations": [{"imagenet_index": 7, "name": "b"},
                                                  {"imagenet_index": 5, "name": "a"}]})
    assert len(ok.translations) == 2
    with pytest.raises(ValidationError):
        schema.model_validate({"translations": [{"imagenet_index": 5, "name": "a"}]})
    with pytest.raises(ValidationError):
        schema.model_validate({"translations": [{"imagenet_index": 5, "name": "a"},
                                                {"imagenet_index": 7, "name": " "}]})


def test_schema_rejects_latin_letters_in_russian_and_arabic_only():
    bad = {"translations": [{"imagenet_index": 25, "name": "السلمander الناري"}]}
    with pytest.raises(ValidationError):
        reply_schema([25], "ar").model_validate(bad)
    with pytest.raises(ValidationError):
        reply_schema([25], "ru").model_validate({"translations": [{"imagenet_index": 25, "name": "саламandra"}]})
    assert reply_schema([25], "ar").model_validate({"translations": [{"imagenet_index": 25, "name": "سمندل ناري"}]})
    assert reply_schema([25], "es").model_validate({"translations": [{"imagenet_index": 25, "name": "salamandra"}]})
