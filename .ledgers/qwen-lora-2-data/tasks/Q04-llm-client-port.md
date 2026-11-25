# Q04 — Port the SatIR LLM client
REPO: this · Depends: — · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> add my implementation for endpoint to the plan

The owner already has a tested client for the course LLM gateway in another repo. This task copies it
into this repo as `src/llm/`, renamed and re-configured (ADR-QL12), so Q05 can translate the class names
MUSE misses. Q05 owns the actual translation calls.

## Before / After

| | Today | After this task |
|---|---|---|
| Code that wants an LLM reply | No client in this repo | `from src.llm import LLMClient; LLMClient(stage="translate").complete(messages, schema=...)` |
| Where the key lives | Nowhere here | `NLP_LLM_API_KEY` in the environment or this repo's `.env`, gitignored |
| A repeated identical call | — | Served from `cache/llm.sqlite`, costs nothing |
| A call that would push spend past 50 HKD | — | Refused before sending (`BudgetExceeded`) |
| `git status` after the owner creates `.env` | `.env` would show as untracked and could be committed | `.env` and `cache/` are ignored |

**Unchanged on purpose:** the reference copy in `.ledgers/qwen-lora-2-data/reference/satir-llm/` (read only); every existing module and
test in this repo.

## Security boundaries
- **Never read, print, copy or commit the key.** Do not `cat` any `.env`. The person running this ledger
  (Uffe) sets his own `NLP_LLM_API_KEY` in `.env` himself (ADR-QL17). To check the key is present, use only
  `.venv/bin/python -c "from src.llm.client import read_api_key; read_api_key(); print('key present')"`.
- Add `.env` and `cache/` to `.gitignore` **before** any other step, and confirm with `git check-ignore`.
- Keep TLS verification on (certifi). Keep the client's redaction of the key in errors and `repr`.
- Live calls need only the key in `.env`; gateway access is settled (ADR-QL17).

## Context (anchors)
- `.ledgers/qwen-lora-2-data/reference/llm-gateway.md` — gateway endpoints with curl and Python examples
  (`GET /models`, `POST /chat/completions`), request and response shape, models and prices, retries.
- Source (read only): `.ledgers/qwen-lora-2-data/reference/satir-llm/` — verbatim copy of the owner's SatIR
  client, in this repo (ADR-QL17); paths below are relative to it. Its `README.md` lists the files.
  - `src/satir/llm/__init__.py` (31 lines), `client.py` (496), `cache.py` (126), `cost.py` (175).
  - `client.py:46` `KEY_ENV = "SATIR_LLM_API_KEY"`; `:114` `SATIR_LLM_CONFIG`; `:118` `read_api_key`;
    `:494` `list_models(client)` (free `GET /models`).
  - `cache.py:43` `SATIR_LLM_MODE` (`live` default, `replay` never touches the network).
  - `config/llm.yaml` — base URL, budget, cache path, timeouts, retries, model prices, stages.
  - Tests: `tests/satir_test_llm_client.py` (319 lines, local HTTP server fixture, no network),
    `tests/satir_test_llm_cache.py` (81); renamed so pytest does not collect them in the ledger.
  - Dependencies: `requests`, `certifi`, `pydantic>=2`, `pyyaml` (see the reference README).
- This repo: `requirements.txt` has none of those four; `.gitignore` has no `.env` or `cache/` rule.

## Files touched
- `.gitignore` — edit (add `.env`, `cache/`)
- `src/llm/__init__.py`, `src/llm/client.py`, `src/llm/cache.py`, `src/llm/cost.py` — create (copies)
- `config/llm.yaml` — create
- `tests/test_llm_client.py`, `tests/test_llm_cache.py` — create (copies)
- `requirements.txt` — edit
- `README.md` — edit (one Quickstart line: put `NLP_LLM_API_KEY=` in `.env` for LLM steps)

## Steps
- [ ] `.gitignore`: add `.env` and `cache/`; `git check-ignore -v .env cache/llm.sqlite` prints both rules.
- [ ] Copy the four modules from the reference folder into `src/llm/` and the two test files into `tests/` as
      `test_llm_client.py` / `test_llm_cache.py`; replace `satir.llm` → `src.llm`, `SATIR_LLM_` →
      `NLP_LLM_`, logger name `satir.llm` → `src.llm`, and SatIR-specific docstring references
      (S11, ADR-S.., paper A.8) with "ported from SatIR (owner's other project)". Logic unchanged.
- [ ] `config/llm.yaml`: same base URL, timeouts, retries and model table; `budget_hkd: 50`;
      `cache_path: cache/llm.sqlite`; stages `default` (deepseek-flash), `smoke` (glm-5.3-flash,
      max_tokens 1024) and `translate` (glm-5.3-flash, max_tokens 2048); drop the `patient` stage.
- [ ] Add `requests`, `certifi`, `pydantic>=2`, `pyyaml` to `requirements.txt`; install into `.venv`.
- [ ] Run the ported tests; fix only import or path issues, never test expectations.
- [ ] Live smoke (only after the owner's gateway answer and key): list models, then one `smoke` stage
      call ("Reply with the word ok."), then the same call again and confirm it came from the cache.
- [ ] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- `src/llm` imports and its tests pass without network.
- `.env` and `cache/` are ignored.
- Live: `list_models` returns the gateway's models and the cached second call costs nothing (or the task
  is `blocked` on the gateway question, with everything else done).

## Verification
```bash
.venv/bin/python -m pytest -q tests && git check-ignore -q .env && git check-ignore -q cache/llm.sqlite && echo "ignore ok" && ! git ls-files --error-unmatch .env 2>/dev/null
```

Then live (after the owner's go-ahead):
```bash
.venv/bin/python -c "from src.llm.client import LLMClient, list_models; print(list_models(LLMClient(stage='smoke')))"
.venv/bin/python -c "from src.llm.client import LLMClient; c=LLMClient(stage='smoke'); print(c.complete([{'role':'user','content':'Reply with the word ok.'}]))"
```
Expected: a list of model ids including `glm-5.3-flash`; a reply containing "ok"; running the second
command again returns at once (cache hit). Adjust the `complete` call to the ported signature if it differs
and record the exact command in `## Notes`.

## Notes
