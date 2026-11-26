# SatIR LLM client — reference copy for Q04

Verbatim copy of the owner's tested client for the course LLM gateway, from the owner's SatIR project
(commit `a4abcf9`, copied 2026-11-25). It lives here so task Q04 can port it without access
to the SatIR repo. **Not product code:** nothing imports it, and the test files are renamed
(`satir_test_*.py`) so pytest never collects them.

| File | What |
|---|---|
| `src/satir/llm/client.py` | `LLMClient(stage=...)`, `.complete(messages, schema=...)`, `list_models`, retries, key handling (`SATIR_LLM_API_KEY`) |
| `src/satir/llm/cache.py` | SQLite response cache; `SATIR_LLM_MODE` = `live` / `replay` |
| `src/satir/llm/cost.py` | cost ledger and the hard spending cap |
| `src/satir/llm/__init__.py` | exports |
| `config/llm.yaml` | gateway `https://st4011.loping151.net/v1`, models and prices, stages (no secrets) |
| `tests/satir_test_llm_client.py`, `tests/satir_test_llm_cache.py` | the original tests (local HTTP server, no network; the key in them is a dummy) |

Dependencies: `requests`, `certifi`, `pydantic>=2`, `pyyaml`. Q04 copies these into `src/llm/`,
renames `satir.llm` → `src.llm` and `SATIR_LLM_` → `NLP_LLM_`, and sets `budget_hkd: 50` (ADR-QL12).
Endpoint examples without the client (curl, Python, request/response shape): `../llm-gateway.md`.
No key is in this folder; each person puts their own `NLP_LLM_API_KEY` in `.env`.
