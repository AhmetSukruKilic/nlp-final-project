"""LLM client against a fake OpenAI-compatible server on localhost, ported from SatIR (owner's other project). No real network."""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import BaseModel

from src.llm import client as client_mod
from src.llm.client import (
    BudgetExceeded,
    CacheMiss,
    LLMClient,
    LLMHTTPError,
    LLMOutputError,
    SchemaValidationFailed,
    list_models,
)

SECRET = "sk-test-SECRET-do-not-leak-1234567890"
MSGS = [{"role": "user", "content": "Reply with exactly: OK"}]


def ok(content="OK", finish="stop", prompt=12, completion=30, reasoning=25):
    return 200, {
        "id": "x",
        "model": "fake-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def err(status, message="boom", code="x"):
    return status, {"error": {"code": code, "message": message, "type": "new_api_error"}}


class FakeGateway:
    """Serves a scripted queue of (status, body) replies; records every request."""

    def __init__(self):
        self.replies = []
        self.requests = []
        gw = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                gw.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                if self.path.endswith("/models"):
                    status, payload = 200, {"data": [{"id": m} for m in ("fake-model", "other")]}
                else:
                    status, payload = gw.replies.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _reply

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    @property
    def posts(self):
        return [r for r in self.requests if r["path"].endswith("/chat/completions")]


@pytest.fixture
def gw():
    g = FakeGateway()
    yield g
    g.server.shutdown()


@pytest.fixture(autouse=True)
def fresh_shared_state():
    client_mod._LEDGERS.clear()
    client_mod._CACHES.clear()
    client_mod._SEMAPHORES.clear()


def make_config(gw, tmp_path, budget=500.0, max_tokens=100):
    return {
        "base_url": gw.url,
        "budget_hkd": budget,
        "hkd_per_usd": 7.8,
        "cache_path": str(tmp_path / "llm.sqlite"),
        "timeouts": {"connect_s": 2, "read_s": 5, "read_cap_s": 5, "total_cap_s": 30},
        "retries": {"max_attempts": 5, "base_backoff_s": 0.01, "backoff_cap_s": 0.02},
        "models": {
            "fake-model": {
                "price_in": 1.0,
                "price_out": 2.0,
                "token_param": "max_tokens",
                "concurrency": 2,
                "params": {"temperature": 0, "seed": 42},
            }
        },
        "stages": {"default": {"model": "fake-model", "max_tokens": max_tokens}},
    }


def make_client(gw, tmp_path, mode="live", **kw):
    sleeps = []
    c = LLMClient(
        "test.stage", config=make_config(gw, tmp_path, **kw), mode=mode, api_key=SECRET, sleep=sleeps.append
    )
    return c, sleeps


def test_success_sends_config_params_and_meters(gw, tmp_path):
    gw.replies = [ok()]
    c, _ = make_client(gw, tmp_path)
    r = c.complete_full(MSGS)
    assert r.content == "OK" and not r.cached
    body = gw.posts[0]["body"]
    assert body["model"] == "fake-model" and body["max_tokens"] == 100 and body["seed"] == 42
    assert gw.posts[0]["auth"] == f"Bearer {SECRET}"
    assert (r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.reasoning_tokens) == (12, 30, 25)
    assert r.cost_hkd == pytest.approx((12 * 1.0 + 30 * 2.0) / 1e6 * 7.8)
    assert c.ledger.spent_hkd() == pytest.approx(r.cost_hkd)


def test_401_fails_without_retry(gw, tmp_path):
    gw.replies = [err(401, "invalid token")]
    c, sleeps = make_client(gw, tmp_path)
    with pytest.raises(LLMHTTPError) as ei:
        c.complete(MSGS)
    assert ei.value.status == 401 and len(gw.posts) == 1 and sleeps == []
    assert c.ledger.spent_hkd() == 0


def test_429_then_success_retries_with_backoff(gw, tmp_path):
    gw.replies = [err(429, "rate limited"), err(503, "busy"), ok()]
    c, sleeps = make_client(gw, tmp_path)
    assert c.complete(MSGS) == "OK"
    assert len(gw.posts) == 3 and len(sleeps) == 2
    assert all(0 <= s <= 0.02 for s in sleeps)


def test_5xx_gives_up_after_max_attempts(gw, tmp_path):
    gw.replies = [err(500)] * 5
    c, sleeps = make_client(gw, tmp_path)
    with pytest.raises(LLMHTTPError) as ei:
        c.complete(MSGS)
    assert ei.value.status == 500 and len(gw.posts) == 5 and len(sleeps) == 4


def test_length_retries_once_with_doubled_max_tokens(gw, tmp_path):
    gw.replies = [ok(content="{\"trunc", finish="length"), ok()]
    c, _ = make_client(gw, tmp_path)
    assert c.complete(MSGS) == "OK"
    assert [p["body"]["max_tokens"] for p in gw.posts] == [100, 200]
    statuses = [r["stage"] for r in c.ledger.summary()]
    assert statuses == ["test.stage"]
    # the truncated attempt was billed too
    assert c.ledger.summary()[0]["calls"] == 2


def test_length_twice_fails(gw, tmp_path):
    gw.replies = [ok(finish="length"), ok(finish="length")]
    c, _ = make_client(gw, tmp_path)
    with pytest.raises(LLMOutputError):
        c.complete(MSGS)
    assert len(gw.posts) == 2


def test_none_content_is_a_failure_and_retried(gw, tmp_path):
    gw.replies = [ok(content=None), ok(content=None)]
    c, _ = make_client(gw, tmp_path)
    with pytest.raises(LLMOutputError):
        c.complete(MSGS)
    gw.replies = [ok(content=None), ok(content="fine")]
    assert c.complete([{"role": "user", "content": "again"}]) == "fine"


def test_budget_refusal_sends_nothing(gw, tmp_path):
    # worst case = 100 tokens * $2/1M * 7.8 = HK$0.00156 > budget
    c, _ = make_client(gw, tmp_path, budget=0.001)
    with pytest.raises(BudgetExceeded):
        c.complete(MSGS)
    assert gw.posts == []


def test_budget_counts_previous_spend(gw, tmp_path):
    gw.replies = [ok(completion=100)]
    # one call fits (worst case 0.00156); after it spends ~0.0016 a second one does not
    c, _ = make_client(gw, tmp_path, budget=0.0025)
    c.complete(MSGS)
    with pytest.raises(BudgetExceeded):
        c.complete([{"role": "user", "content": "second"}])
    assert len(gw.posts) == 1


def test_cache_hit_makes_zero_http_requests(gw, tmp_path):
    gw.replies = [ok()]
    c, _ = make_client(gw, tmp_path)
    first = c.complete_full(MSGS)
    n = len(gw.requests)
    second = c.complete_full(MSGS)
    assert len(gw.requests) == n
    assert second.cached and second.content == first.content and second.cost_hkd == 0
    rows = c.ledger.summary()
    assert rows[0]["calls"] == 1 and rows[0]["hits"] == 1


def test_record_mode_bypasses_cache(gw, tmp_path):
    gw.replies = [ok("first"), ok("second")]
    c, _ = make_client(gw, tmp_path)
    c.complete(MSGS)
    rec, _ = make_client(gw, tmp_path, mode="record")
    assert rec.complete(MSGS) == "second"
    assert c.complete(MSGS) == "second"  # overwritten
    assert len(gw.posts) == 2


def test_replay_miss_raises_naming_stage_and_hash(gw, tmp_path):
    c, _ = make_client(gw, tmp_path, mode="replay")
    with pytest.raises(CacheMiss) as ei:
        c.complete(MSGS)
    assert "test.stage" in str(ei.value) and ei.value.key in str(ei.value)
    assert gw.requests == []


def test_replay_hit_works_without_key(gw, tmp_path):
    gw.replies = [ok()]
    c, _ = make_client(gw, tmp_path)
    c.complete(MSGS)
    r = LLMClient("test.stage", config=make_config(gw, tmp_path), mode="replay", api_key=None)
    assert r.complete(MSGS) == "OK"


class Answer(BaseModel):
    answer: str
    score: int


def test_schema_validation_and_repair(gw, tmp_path):
    gw.replies = [
        ok('```json\n{"answer": "yes"}\n```'),  # missing field
        ok('Here: {"answer": "yes", "score": 3}'),
    ]
    c, _ = make_client(gw, tmp_path)
    out = c.complete(MSGS, schema=Answer)
    assert out == Answer(answer="yes", score=3)
    repair_msgs = gw.posts[1]["body"]["messages"]
    assert "score" in repair_msgs[-1]["content"] and repair_msgs[-2]["role"] == "assistant"


def test_schema_failure_after_repair_raises(gw, tmp_path):
    gw.replies = [ok("not json"), ok("still not json")]
    c, _ = make_client(gw, tmp_path)
    with pytest.raises(SchemaValidationFailed):
        c.complete(MSGS, schema=Answer)


def test_key_never_in_logs_errors_repr_or_cache(gw, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    gw.replies = [err(429, f"echo Bearer {SECRET}"), ok(), err(401, f"bad key {SECRET}")]
    c, _ = make_client(gw, tmp_path)
    c.complete(MSGS)
    c.complete(MSGS)  # cache hit
    with pytest.raises(LLMHTTPError) as ei:
        c.complete([{"role": "user", "content": "other"}])
    assert SECRET not in str(ei.value) and SECRET not in repr(ei.value)
    assert SECRET not in repr(c)
    assert caplog.records and SECRET not in caplog.text
    assert SECRET.encode() not in (tmp_path / "llm.sqlite").read_bytes()


def test_list_models(gw, tmp_path):
    c, _ = make_client(gw, tmp_path)
    assert list_models(c) == ["fake-model", "other"]
    assert gw.requests[0]["path"] == "/v1/models"


def test_stage_resolution_longest_prefix(gw, tmp_path):
    cfg = make_config(gw, tmp_path)
    cfg["stages"]["patient"] = {"model": "fake-model", "max_tokens": 7}
    cfg["stages"]["patient.parse"] = {"model": "fake-model", "max_tokens": 9}
    assert LLMClient("patient.parse.step1", config=cfg, api_key=SECRET).max_tokens == 9
    assert LLMClient("patient.other", config=cfg, api_key=SECRET).max_tokens == 7
    assert LLMClient("trial", config=cfg, api_key=SECRET).max_tokens == 100


def test_read_api_key_from_dotenv(tmp_path):
    from src.llm.client import MissingAPIKey, read_api_key

    env_file = tmp_path / ".env"
    env_file.write_text(f'# comment\nexport NLP_LLM_API_KEY="{SECRET}"\n')
    assert read_api_key({}, env_file) == SECRET
    assert read_api_key({"NLP_LLM_API_KEY": "from-env"}, env_file) == "from-env"
    with pytest.raises(MissingAPIKey) as ei:
        read_api_key({}, tmp_path / "absent")
    assert SECRET not in str(ei.value)


def test_stage_params_override_model_params(gw, tmp_path):
    """`stages.<name>.params` merges over the model's params (and so enters the cache key)."""
    cfg = make_config(gw, tmp_path)
    cfg["stages"]["patient"] = {"model": "fake-model", "max_tokens": 50, "params": {"temperature": 0.6}}
    hot = LLMClient("patient.extract", config=cfg, mode="replay", api_key=None)
    cold = LLMClient("other", config=cfg, mode="replay", api_key=None)
    assert hot._sampling(50) == {"temperature": 0.6, "seed": 42, "max_tokens": 50}
    assert cold._sampling(50) == {"temperature": 0, "seed": 42, "max_tokens": 50}
