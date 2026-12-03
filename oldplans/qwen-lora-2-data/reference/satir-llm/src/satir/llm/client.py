"""The one LLM client of the project (S11, ADR-S13, ADR-S24).

    LLMClient(stage="patient.parse").complete(messages, schema=MyModel)

- Talks to the course gateway (OpenAI-compatible `POST {base_url}/chat/completions`) with plain
  `requests`; TLS verification stays on (certifi CA bundle).
- Model, token parameter, sampling params and `max_tokens` come from `config/llm.yaml` per stage.
- Every reply is cached (`satir.llm.cache`); `SATIR_LLM_MODE=replay` never touches the network.
- Every attempt that reached the model is metered (`satir.llm.cost`); a call whose worst case would
  cross `budget_hkd` raises `BudgetExceeded` before sending.
- Errors: 4xx other than 429 fail at once; 429 / 5xx / timeouts / connection errors are retried
  with exponential full-jitter backoff (authors' smt_core/inference_engine.py:150-165).
- `finish_reason == "length"` or `content is None` is a failure, retried once with doubled
  `max_tokens`.
- Structured output: JSON extracted from the reply and validated with pydantic; one repair retry
  quoting the validation error, then `SchemaValidationFailed` (the caller's fallback).

The API key is read only from SATIR_LLM_API_KEY (environment, else `.env`). It is never logged,
cached, put in an exception or shown by `repr`.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import certifi
import requests
import yaml
from pydantic import TypeAdapter, ValidationError

from satir.llm.cache import ResponseCache, cache_key, get_mode
from satir.llm.cost import BudgetExceeded, CostLedger, Price, Usage, cost_hkd, estimate_hkd

log = logging.getLogger("satir.llm")

DEFAULT_CONFIG = Path("config/llm.yaml")
KEY_ENV = "SATIR_LLM_API_KEY"

__all__ = [
    "BudgetExceeded",
    "CacheMiss",
    "LLMClient",
    "LLMError",
    "LLMHTTPError",
    "LLMOutputError",
    "LLMResult",
    "LLMTransientError",
    "MissingAPIKey",
    "SchemaValidationFailed",
    "extract_json",
    "list_models",
    "load_config",
    "read_api_key",
]


# ---------------------------------------------------------------- errors


class LLMError(RuntimeError):
    """Base class. Messages never contain the API key."""


class MissingAPIKey(LLMError):
    pass


class CacheMiss(LLMError):
    def __init__(self, stage: str, key: str):
        super().__init__(f"replay mode: no cached response for stage={stage!r} prompt_hash={key}")
        self.stage = stage
        self.key = key


class LLMHTTPError(LLMError):
    """Non-retryable HTTP error (401/400/404/...), or a retryable one after the last attempt."""

    def __init__(self, status: int, message: str, code: Any = None, err_type: str | None = None):
        super().__init__(f"HTTP {status}: {err_type or 'error'} {code or ''}: {message}".replace("  ", " "))
        self.status = status
        self.code = code
        self.err_type = err_type


class LLMTransientError(LLMError):
    """Timeout or connection error after the last attempt (or the total time cap)."""


class LLMOutputError(LLMError):
    """The model returned `finish_reason == "length"` or no content, even after the retry."""


class SchemaValidationFailed(LLMError):
    def __init__(self, stage: str, error: str, content: str):
        super().__init__(f"stage={stage!r}: reply failed schema validation after repair: {error}")
        self.stage = stage
        self.error = error
        self.content = content


# ---------------------------------------------------------------- config and key


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or os.environ.get("SATIR_LLM_CONFIG") or DEFAULT_CONFIG)
    return yaml.safe_load(p.read_text())


def read_api_key(env: dict[str, str] | None = None, dotenv: str | Path = ".env") -> str:
    """SATIR_LLM_API_KEY from the environment, else from `.env`. Never echoed anywhere."""
    env = os.environ if env is None else env
    value = env.get(KEY_ENV, "").strip()
    if value:
        return value
    p = Path(dotenv)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            name, sep, rest = line.partition("=")
            if sep and name.strip() == KEY_ENV:
                value = rest.strip().strip("'\"")
                if value:
                    return value
    raise MissingAPIKey(f"{KEY_ENV} is not set in the environment or in {p}")


def resolve_stage(stages: dict[str, Any], stage: str) -> dict[str, Any]:
    """Longest dotted prefix of `stage` present in `stages`, else `default`."""
    parts = stage.split(".")
    for i in range(len(parts), 0, -1):
        name = ".".join(parts[:i])
        if name in stages:
            return stages[name]
    return stages["default"]


# ---------------------------------------------------------------- shared state


_SEMAPHORES: dict[tuple[str, str], threading.BoundedSemaphore] = {}
_LEDGERS: dict[Path, CostLedger] = {}
_CACHES: dict[Path, ResponseCache] = {}
_SHARED_LOCK = threading.Lock()


def _semaphore(base_url: str, model: str, limit: int) -> threading.BoundedSemaphore:
    with _SHARED_LOCK:
        key = (base_url, model)
        if key not in _SEMAPHORES:
            _SEMAPHORES[key] = threading.BoundedSemaphore(max(int(limit), 1))
        return _SEMAPHORES[key]


def _shared_store(path: Path, budget: float) -> tuple[ResponseCache, CostLedger]:
    """One cache and one ledger per SQLite file, so budget reservations are shared by all clients."""
    path = path.resolve()
    with _SHARED_LOCK:
        if path not in _CACHES:
            _CACHES[path] = ResponseCache(path)
        if path not in _LEDGERS:
            _LEDGERS[path] = CostLedger(path, budget)
        ledger = _LEDGERS[path]
        ledger.budget_hkd = float(budget)
        return _CACHES[path], ledger


# ---------------------------------------------------------------- JSON extraction


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON from a model reply: whole text, else a ``` fenced block, else the outermost {...}/[...]."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        start = min(starts)
        end = text.rfind("}" if text[start] == "{" else "]")
        if end > start:
            return json.loads(text[start:end + 1])
    raise json.JSONDecodeError("no JSON object or array found", text, 0)


# ---------------------------------------------------------------- client


@dataclass
class LLMResult:
    content: str
    finish_reason: str | None
    usage: Usage
    cost_hkd: float
    cached: bool
    cache_key: str
    model: str
    stage: str
    parsed: Any = field(default=None, repr=False)


class LLMClient:
    def __init__(
        self,
        stage: str = "default",
        *,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        mode: str | None = None,
        api_key: str | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.config = config if config is not None else load_config(config_path)
        self.stage = stage
        self.mode = mode or get_mode()
        stage_cfg = resolve_stage(self.config["stages"], stage)
        self.model = stage_cfg["model"]
        if self.model not in self.config["models"]:
            raise LLMError(f"stage {stage!r} names model {self.model!r}, absent from llm.yaml models")
        self.model_cfg = self.config["models"][self.model]
        self.max_tokens = int(stage_cfg["max_tokens"])
        self.stage_params = dict(stage_cfg.get("params") or {})  # per-stage override (ADR-S27)
        self.price = Price.from_config(self.model_cfg)
        self.hkd_per_usd = float(self.config["hkd_per_usd"])
        self.base_url = self.config["base_url"].rstrip("/")
        self.cache, self.ledger = _shared_store(
            Path(self.config.get("cache_path", "cache/llm.sqlite")), self.config["budget_hkd"]
        )
        self._key = api_key  # read lazily: replay mode never needs it
        self._session = session or requests.Session()
        self._session.verify = certifi.where()
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"LLMClient(stage={self.stage!r}, model={self.model!r}, mode={self.mode!r})"

    # -------------------------------------------------- public API

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: Any = None,
        *,
        template_sha: str = "",
        max_tokens: int | None = None,
    ) -> Any:
        """Reply content (str), or the validated `schema` instance when a schema is given."""
        result = self.complete_full(messages, schema, template_sha=template_sha, max_tokens=max_tokens)
        return result.parsed if schema is not None else result.content

    def complete_full(
        self,
        messages: list[dict[str, Any]],
        schema: Any = None,
        *,
        template_sha: str = "",
        max_tokens: int | None = None,
    ) -> LLMResult:
        result = self._complete_raw(messages, template_sha, max_tokens)
        if schema is None:
            return result
        adapter = TypeAdapter(schema)
        try:
            result.parsed = adapter.validate_python(extract_json(result.content))
            return result
        except (json.JSONDecodeError, ValidationError) as exc:
            error = str(exc)
        log.info("schema repair stage=%s key=%s", self.stage, result.cache_key[:12])
        repair = list(messages) + [
            {"role": "assistant", "content": result.content},
            {
                "role": "user",
                "content": "Your previous reply failed validation:\n"
                + error
                + "\nReply again with only the corrected JSON, nothing else.",
            },
        ]
        fixed = self._complete_raw(repair, template_sha, max_tokens)
        try:
            fixed.parsed = adapter.validate_python(extract_json(fixed.content))
            return fixed
        except (json.JSONDecodeError, ValidationError) as exc:
            raise SchemaValidationFailed(self.stage, str(exc), fixed.content) from None

    # -------------------------------------------------- cache layer

    def _sampling(self, max_tokens: int) -> dict[str, Any]:
        sampling = {**(self.model_cfg.get("params") or {}), **self.stage_params}
        sampling[self.model_cfg.get("token_param", "max_tokens")] = max_tokens
        return sampling

    def _complete_raw(
        self, messages: list[dict[str, Any]], template_sha: str, max_tokens: int | None
    ) -> LLMResult:
        sampling = self._sampling(int(max_tokens or self.max_tokens))
        key = cache_key(self.model, self.stage, template_sha, messages, sampling)
        if self.mode != "record":
            hit = self.cache.get(key)
            if hit is not None:
                usage = Usage.from_response(hit.usage)
                self.ledger.record(
                    stage=self.stage, model=self.model, cache_key=key, status="hit", usage=usage, cost=0.0
                )
                log.info("hit stage=%s model=%s key=%s", self.stage, self.model, key[:12])
                return LLMResult(
                    hit.response.get("content") or "",
                    hit.response.get("finish_reason"),
                    usage,
                    0.0,
                    True,
                    key,
                    self.model,
                    self.stage,
                )
        if self.mode == "replay":
            raise CacheMiss(self.stage, key)

        body = {"model": self.model, "messages": messages, **sampling}
        data, usage, cost = self._send_checked(body, key)
        choice = data["choices"][0]
        response = {
            "content": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
            "model": data.get("model", self.model),
        }
        self.cache.put(
            key,
            model=self.model,
            stage=self.stage,
            template_sha=template_sha,
            request={"messages": messages, "sampling": sampling},
            response=response,
            usage=data.get("usage") or {},
        )
        return LLMResult(
            response["content"], response["finish_reason"], usage, cost, False, key, self.model, self.stage
        )

    # -------------------------------------------------- output checks

    def _send_checked(self, body: dict[str, Any], key: str) -> tuple[dict[str, Any], Usage, float]:
        """Send; on `length` or empty content, retry once with doubled max_tokens."""
        token_param = self.model_cfg.get("token_param", "max_tokens")
        for attempt in (1, 2):
            data, usage, cost = self._send_metered(body, key)
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content")
            finish = choice.get("finish_reason")
            if finish != "length" and content is not None:
                return data, usage, cost
            problem = "length" if finish == "length" else "empty"
            log.warning(
                "%s stage=%s model=%s key=%s max_tokens=%s attempt=%d",
                problem, self.stage, self.model, key[:12], body[token_param], attempt,
            )
            if attempt == 2:
                raise LLMOutputError(
                    f"stage={self.stage!r} model={self.model!r}: finish_reason={finish!r}, "
                    f"content {'empty' if content is None else 'truncated'} at "
                    f"{token_param}={body[token_param]} (after one retry with doubled limit)"
                )
            body = {**body, token_param: int(body[token_param]) * 2}
        raise AssertionError("unreachable")

    def _send_metered(self, body: dict[str, Any], key: str) -> tuple[dict[str, Any], Usage, float]:
        token_param = self.model_cfg.get("token_param", "max_tokens")
        held = self.ledger.reserve(estimate_hkd(int(body[token_param]), self.price, self.hkd_per_usd))
        try:
            data = self._post_with_retries("/chat/completions", body)
            usage = Usage.from_response(data.get("usage"))
            cost = cost_hkd(usage, self.price, self.hkd_per_usd)
            choice = (data.get("choices") or [{}])[0]
            status = (
                "length" if choice.get("finish_reason") == "length"
                else "empty" if (choice.get("message") or {}).get("content") is None
                else "ok"
            )
            self.ledger.record(
                stage=self.stage, model=self.model, cache_key=key, status=status, usage=usage, cost=cost
            )
            log.info(
                "%s stage=%s model=%s key=%s prompt=%d completion=%d reasoning=%d cached=%d hkd=%.5f",
                status, self.stage, self.model, key[:12], usage.prompt_tokens,
                usage.completion_tokens, usage.reasoning_tokens, usage.cached_tokens, cost,
            )
            return data, usage, cost
        finally:
            self.ledger.release(held)

    # -------------------------------------------------- HTTP layer

    def _api_key(self) -> str:
        if not self._key:
            self._key = read_api_key()
        return self._key

    def _redact(self, text: str) -> str:
        if self._key:
            text = text.replace(self._key, "***")
        return re.sub(r"(?i)(bearer\s+)\S+", r"\1***", text)

    def _post_with_retries(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return _request_with_retries(self, "POST", path, body)


def _request_with_retries(
    client: LLMClient, method: str, path: str, body: dict[str, Any] | None
) -> dict[str, Any]:
    cfg_t = client.config.get("timeouts", {})
    cfg_r = client.config.get("retries", {})
    connect_s = float(cfg_t.get("connect_s", 10))
    read_s = float(cfg_t.get("read_s", 55))
    read_cap = float(cfg_t.get("read_cap_s", 120))
    total_cap = float(cfg_t.get("total_cap_s", 300))
    attempts = int(cfg_r.get("max_attempts", 5))
    base = float(cfg_r.get("base_backoff_s", 1))
    cap = float(cfg_r.get("backoff_cap_s", 30))

    url = client.base_url + path
    headers = {"Authorization": f"Bearer {client._api_key()}", "Content-Type": "application/json"}
    sem = _semaphore(client.base_url, client.model, client.model_cfg.get("concurrency", 1))
    started = time.monotonic()
    last: LLMError | None = None
    for attempt in range(1, attempts + 1):
        remaining = total_cap - (time.monotonic() - started)
        read = max(min(read_s * 1.5 ** (attempt - 1), read_cap, remaining), 1.0)
        retry_after: float | None = None
        try:
            with sem:
                resp = client._session.request(
                    method, url, json=body, headers=headers, timeout=(connect_s, read)
                )
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = LLMTransientError(client._redact(f"{type(exc).__name__} on {method} {path}: {exc}"))
        else:
            if resp.status_code == 200:
                return resp.json()
            err = _http_error(client, resp)
            if resp.status_code != 429 and resp.status_code < 500:
                raise err
            last = err
            try:
                retry_after = float(resp.headers.get("Retry-After", ""))
            except ValueError:
                retry_after = None
        if attempt == attempts:
            break
        backoff = retry_after if retry_after is not None else random.uniform(0, min(cap, base * 2 ** (attempt - 1)))
        if time.monotonic() - started + backoff >= total_cap:
            log.warning("retry stop: total cap %.0fs reached stage=%s", total_cap, client.stage)
            break
        log.warning("retry %d/%d stage=%s after %s, sleeping %.2fs", attempt, attempts, client.stage, last, backoff)
        client._sleep(backoff)
    assert last is not None
    raise last


def _http_error(client: LLMClient, resp: requests.Response) -> LLMHTTPError:
    code = err_type = None
    message = resp.text[:500]
    try:
        err = resp.json().get("error") or {}
        if isinstance(err, dict):
            message = str(err.get("message", message))
            code = err.get("code")
            err_type = err.get("type")
    except ValueError:
        pass
    return LLMHTTPError(resp.status_code, client._redact(message), code, err_type)


def list_models(client: LLMClient) -> list[str]:
    """`GET {base_url}/models` (free). Returns model IDs."""
    data = _request_with_retries(client, "GET", "/models", None)
    return sorted(m["id"] for m in data.get("data", []))
