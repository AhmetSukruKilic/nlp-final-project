"""Response cache: keys, get/put, modes, ported from SatIR (owner's other project). No network."""

import pytest

from src.llm.cache import ResponseCache, cache_key, get_mode
from src.llm.cost import CostLedger, Price, Usage, cost_hkd

MSGS = [{"role": "user", "content": "hi"}]
SAMPLING = {"temperature": 0, "max_tokens": 16}


def test_key_is_deterministic_and_order_insensitive_for_params():
    a = cache_key("m", "s", "t", MSGS, {"temperature": 0, "max_tokens": 16})
    b = cache_key("m", "s", "t", MSGS, {"max_tokens": 16, "temperature": 0})
    assert a == b and len(a) == 64


@pytest.mark.parametrize(
    "change",
    [
        dict(model="m2"),
        dict(stage="s2"),
        dict(template_sha="t2"),
        dict(messages=[{"role": "user", "content": "hi!"}]),
        dict(sampling={"temperature": 0, "max_tokens": 32}),
    ],
)
def test_key_changes_with_every_component(change):
    base = dict(model="m", stage="s", template_sha="t", messages=MSGS, sampling=SAMPLING)
    assert cache_key(**base) != cache_key(**{**base, **change})


def test_put_get_roundtrip_and_overwrite(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    k = cache_key("m", "s", "t", MSGS, SAMPLING)
    assert cache.get(k) is None
    kw = dict(model="m", stage="s", template_sha="t", request={"messages": MSGS})
    cache.put(k, response={"content": "one"}, usage={"prompt_tokens": 3}, **kw)
    hit = cache.get(k)
    assert hit.response["content"] == "one" and hit.usage["prompt_tokens"] == 3 and hit.created_at > 0
    cache.put(k, response={"content": "two"}, usage={}, **kw)  # record mode overwrites
    assert cache.get(k).response["content"] == "two"
    assert len(cache) == 1
    # persisted on disk
    assert ResponseCache(tmp_path / "c.sqlite").get(k).response["content"] == "two"


def test_mode_from_env():
    assert get_mode({}) == "live"
    assert get_mode({"NLP_LLM_MODE": "Replay"}) == "replay"
    assert get_mode({"NLP_LLM_MODE": "record"}) == "record"
    with pytest.raises(ValueError):
        get_mode({"NLP_LLM_MODE": "offline"})


def test_cost_formula_counts_reasoning_inside_completion_and_cached_prompt():
    price = Price(price_in=2.0, price_out=10.0, price_cached_in=0.5)
    usage = Usage.from_response(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "completion_tokens_details": {"reasoning_tokens": 400},
            "prompt_cache_hit_tokens": 200,
        }
    )
    assert (usage.reasoning_tokens, usage.cached_tokens) == (400, 200)
    # (800*2 + 200*0.5 + 500*10) / 1e6 USD * 8
    assert cost_hkd(usage, price, 8.0) == pytest.approx((1600 + 100 + 5000) / 1e6 * 8)


def test_ledger_summary_and_stage_prefix(tmp_path):
    led = CostLedger(tmp_path / "c.sqlite", budget_hkd=1.0)
    u = Usage(10, 5, 2, 0)
    led.record(stage="patient.parse", model="m", cache_key="k", status="ok", usage=u, cost=0.1)
    led.record(stage="patient.parse", model="m", cache_key="k", status="hit", usage=u, cost=0.0)
    led.record(stage="trial.parse", model="m", cache_key="k2", status="ok", usage=u, cost=0.2)
    assert led.spent_hkd() == pytest.approx(0.3)
    rows = led.summary("patient")
    assert len(rows) == 1 and rows[0]["calls"] == 1 and rows[0]["hits"] == 1
    assert {r["stage"] for r in led.summary()} == {"patient.parse", "trial.parse"}
    assert led.would_exceed(0.71) and not led.would_exceed(0.69)
