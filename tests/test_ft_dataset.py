import numpy as np
import pytest

from src.ft_dataset import (IGNORE, LANGS, PHOTOS_PER_CLASS, WORD_QUESTION, build_examples, collate, encode,
                            load_image, prompt)

SPLIT = [{"imagenet_index": "1", "class_name": "goldfish, Carassius auratus", "english": "goldfish", "role": "train"},
         {"imagenet_index": "3", "class_name": "tiger shark", "english": "tiger shark", "role": "dev"},
         {"imagenet_index": "2", "class_name": "tench", "english": "tench", "role": "train"}]
NAMES = [{"imagenet_index": "1", "english": "goldfish", "es": "pez dorado", "ru": "золотая рыбка", "ar": "سمكة ذهبية"},
         {"imagenet_index": "2", "english": "tench", "es": "tenca", "ru": "линь", "ar": ""},   # ar leak-dropped
         {"imagenet_index": "3", "english": "tiger shark", "es": "tiburón tigre", "ru": "тигровая акула",
          "ar": "قرش النمر"}]
PHOTOS = {i: [{"file": 0, "row": 100 * i + k} for k in range(50)] for i in (1, 2, 3)}


def _build(seed=0):
    return build_examples(SPLIT, NAMES, PHOTOS, seed)


def test_counts_languages_and_blank_names():
    ex = _build()
    assert len(ex["train"]) == 48 + 32 and len(ex["dev"]) == 48     # class 2 has no Arabic name
    assert {e["lang"] for e in ex["train"]} == set(LANGS)            # never en, fr, ja, zh
    assert not any(e["imagenet_index"] == 2 and e["lang"] == "ar" for e in ex["train"])
    words = [e for e in ex["train"] if e["kind"] == "word" and e["imagenet_index"] == 1 and e["lang"] == "es"]
    assert len(words) == 8 and {(e["style"], e["size_rule"]) for e in words} == {
        (s, r) for s in ("sans", "serif", "bold", "hand") for r in ("lang", "fixed")}
    assert all(e["answer"] == "goldfish" and e["text"] == "pez dorado" for e in words)
    photos = [e for e in ex["train"] if e["kind"] == "photo" and e["imagenet_index"] == 1 and e["lang"] == "ru"]
    assert len(photos) == PHOTOS_PER_CLASS and all(e["answer"] == "золотая рыбка" for e in photos)
    assert photos[0]["question"] == "What is this called in Russian? Answer with the name only."


def test_dev_class_never_in_train():
    ex = _build()
    assert {e["imagenet_index"] for e in ex["dev"]} == {3}
    assert 3 not in {e["imagenet_index"] for e in ex["train"]}


def test_build_is_deterministic_and_seed_changes_photos():
    assert _build(0) == _build(0)
    rows = lambda ex: [e["photo"]["row"] for e in ex["train"] if e["kind"] == "photo"]
    assert rows(_build(0)) != rows(_build(1))


def test_word_question_is_v3_verbatim():
    from scripts.run_behaviour import ASK

    assert WORD_QUESTION == ASK["pixels", "english"]


def test_word_images_render_in_every_style_and_script():
    ex = _build()
    for e in [x for x in ex["train"] + ex["dev"] if x["kind"] == "word"][::3]:
        img = load_image(e, None)
        assert img.shape == (224, 224, 3) and img.dtype == np.uint8 and img.min() < 128   # some ink


@pytest.fixture(scope="module")
def processor():
    try:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True)
    except Exception as err:  # not cached on this machine
        pytest.skip(f"Qwen processor not cached: {err}")


def test_prompt_prefix_is_the_part_v_template(processor):
    from src.vlm import FILLER

    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": FILLER}]}]
    assert prompt(processor, FILLER) == processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def test_labels_cover_only_the_answer_and_end_token(processor):
    e = _build()["train"][0]
    enc = encode(processor, e, load_image(e, None))
    ids, labels = enc["input_ids"], enc["labels"]
    image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert (ids == image_id).sum() == 64                       # 224x224 -> 64 image tokens, as Part V
    assert bool((labels[ids == image_id] == IGNORE).all())
    kept = labels[labels != IGNORE]
    assert processor.tokenizer.decode(kept) == e["answer"] + "<|im_end|>"
    assert bool((kept == ids[-len(kept):]).all())


def test_collate_pads_labels_with_ignore(processor):
    ex = _build()["train"]
    encs = [encode(processor, e, load_image(e, None)) for e in (ex[0], ex[5])]
    b = collate(processor, encs)
    n = max(len(e["input_ids"]) for e in encs)
    assert b["input_ids"].shape == b["labels"].shape == (2, n)
    short = int(np.argmin([len(e["input_ids"]) for e in encs]))
    pad = n - len(encs[short]["input_ids"])
    if pad:
        assert bool((b["labels"][short, -pad:] == IGNORE).all()) and int(b["attention_mask"][short].sum()) == n - pad
