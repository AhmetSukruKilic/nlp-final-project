# Course LLM gateway — endpoint examples for Q04 and Q05

How to call the course LLM gateway directly, without the SatIR repo. Taken from the owner's working client
(`satir-llm/src/satir/llm/client.py`, `satir-llm/config/llm.yaml`, copied 2026-11-25). Use your own course
key. **Never put the key in a file that git tracks**: export it in the shell, or put it in `.env` only after
Q04 has added `.env` to `.gitignore`.

```bash
export NLP_LLM_API_KEY=...        # your own course key; never echo it, never commit it
BASE=https://st4011.loping151.net/v1
```

## Endpoints

| Method | Path | Cost | Use |
|---|---|---|---|
| `GET` | `$BASE/models` | free | list the model ids your key can use; run this first |
| `POST` | `$BASE/chat/completions` | billed per token | OpenAI-compatible chat completion |

Headers on every call: `Authorization: Bearer $NLP_LLM_API_KEY`, `Content-Type: application/json`.

## 1. List models (free smoke test)

```bash
curl -sS "$BASE/models" -H "Authorization: Bearer $NLP_LLM_API_KEY" | python3 -m json.tool | grep '"id"'
```

Expected: ids including `deepseek-flash`, `deepseek-v4-pro`, `glm-5.3`, `glm-5.3-flash` (the list the owner
saw; trust your own output).

## 2. One chat completion

```bash
curl -sS "$BASE/chat/completions" \
  -H "Authorization: Bearer $NLP_LLM_API_KEY" -H "Content-Type: application/json" \
  -d '{
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "Reply with the word ok."}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1024
      }'
```

Response (shape; the fields the client reads):

```json
{
  "model": "deepseek-flash",
  "choices": [
    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 40,
    "completion_tokens_details": {"reasoning_tokens": 38},
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

- The reply is `choices[0].message.content`.
- `finish_reason == "length"` or `content == null` means the model ran out of tokens (reasoning models spend
  most of `max_tokens` thinking): retry once with double `max_tokens`. That is what the client does.
- `completion_tokens` **includes** reasoning tokens, billed at the output price. Some models report cached
  prompt tokens as `prompt_cache_hit_tokens` instead of `prompt_tokens_details.cached_tokens`.

## 3. Models and prices (owner's config, US$ per 1M tokens; check the gateway's own pricing page)

| Model | Input | Output | Concurrency | Notes |
|---|---|---|---|---|
| `glm-5.3-flash` | 0.93 | 3.3 | 8 | cheapest; owner's choice for the `smoke` stage and planned `translate` stage |
| `deepseek-flash` | 2.3 | 9.3 | 8 | owner's default; use if `glm-5.3-flash` times out on a long batch |
| `glm-5.3` | 9.3 | 33 | 5 (upstream limit) | |
| `deepseek-v4-pro` | 10.5 | 31.5 | 8 | |

Parameters the owner sends with every request: `temperature: 0`, `seed: 42`, `max_tokens` (the token
parameter name for all four models). At `temperature: 0` some reasoning models loop; the owner's fix for one
stage was `temperature: 0.6`. The gateway cuts a request at about 60 s, so keep batches small (20 names).

Cost of Q05: about 800 class names × 3 languages, minus what MUSE covers, 20 names per call → under 150 calls;
with `glm-5.3-flash` well under 10 HKD. The client's cap is 50 HKD (`budget_hkd` in `config/llm.yaml`).

## 4. Errors and retries (what the client does; do the same if you call it by hand)

| Status | Action |
|---|---|
| 401 / 403 | wrong or missing key — stop, do not retry |
| other 4xx | bad request — stop and fix the body |
| 429, 5xx, timeout, connection error | retry up to 5 times, full-jitter backoff `uniform(0, min(30, 1·2^(n-1)))` s; obey `Retry-After` |

Timeouts: connect 10 s; read 55 s, growing ×1.5 per attempt up to 120 s; at most 300 s per call in total.

## 5. Python, without the client (what Q04's smoke test checks)

```python
import os, requests
BASE = "https://st4011.loping151.net/v1"
headers = {"Authorization": f"Bearer {os.environ['NLP_LLM_API_KEY']}", "Content-Type": "application/json"}
print(sorted(m["id"] for m in requests.get(f"{BASE}/models", headers=headers, timeout=10).json()["data"]))
body = {"model": "glm-5.3-flash", "temperature": 0, "seed": 42, "max_tokens": 1024,
        "messages": [{"role": "user", "content": "Reply with the word ok."}]}
r = requests.post(f"{BASE}/chat/completions", json=body, headers=headers, timeout=(10, 55)).json()
print(r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"], r["usage"])
```

## 6. With the ported client (after Q04)

```python
from pydantic import BaseModel
from src.llm.client import LLMClient, list_models

print(list_models(LLMClient(stage="smoke")))            # free

class Item(BaseModel):
    imagenet_index: int
    name: str

class Reply(BaseModel):
    translations: list[Item]

msgs = [
    {"role": "system", "content": "You translate ImageNet class names into Spanish. Give the common everyday "
                                  "name a native speaker would use, singular, no article. Answer with JSON only: "
                                  '{"translations": [{"imagenet_index": <int>, "name": <str>}]}'},
    {"role": "user", "content": '[{"imagenet_index": 134, "synonyms": "crane"}, '
                                '{"imagenet_index": 517, "synonyms": "crane"}]'},
]
reply = LLMClient(stage="translate").complete(msgs, schema=Reply)   # cached: a rerun costs nothing
print(reply.translations)
```

The client extracts the JSON from the reply, validates it with pydantic, retries once with the validation
error quoted if it does not fit, and caches every reply in `cache/llm.sqlite` (gitignored after Q04).
`NLP_LLM_MODE=replay` serves only from the cache and never calls the network.
