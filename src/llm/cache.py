"""SQLite response cache for LLM calls, ported from SatIR (owner's other project).

Key = sha256 over (model, stage, prompt_template_sha, rendered messages, sampling params), as
canonical JSON. A row stores the response (content, finish_reason, model), its usage and a timestamp.
Never the API key: requests are cached by their body only, headers never reach this module.

Modes, from NLP_LLM_MODE:
- live (default): read the cache; on a miss call the model and store the reply;
- record: always call the model and overwrite the cached reply;
- replay: cache only; a miss is an error (tests, CI).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("live", "record", "replay")

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key            TEXT PRIMARY KEY,
    model          TEXT NOT NULL,
    stage          TEXT NOT NULL,
    template_sha   TEXT NOT NULL,
    request_json   TEXT NOT NULL,
    response_json  TEXT NOT NULL,
    usage_json     TEXT NOT NULL,
    created_at     REAL NOT NULL
);
"""


def get_mode(env: dict[str, str] | None = None) -> str:
    """The cache mode from NLP_LLM_MODE (default `live`). Unknown values are an error."""
    mode = (env if env is not None else os.environ).get("NLP_LLM_MODE", "live").strip().lower()
    if mode not in MODES:
        raise ValueError(f"NLP_LLM_MODE must be one of {MODES}, got {mode!r}")
    return mode


def cache_key(
    model: str,
    stage: str,
    template_sha: str,
    messages: list[dict[str, Any]],
    sampling: dict[str, Any],
) -> str:
    payload = {
        "model": model,
        "stage": stage,
        "template_sha": template_sha,
        "messages": messages,
        "sampling": sampling,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedResponse:
    key: str
    response: dict[str, Any]
    usage: dict[str, Any]
    created_at: float


class ResponseCache:
    """Thread-safe get/put over one SQLite file (one connection per call, WAL journal)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> CachedResponse | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT response_json, usage_json, created_at FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return CachedResponse(key, json.loads(row[0]), json.loads(row[1]), row[2])

    def put(
        self,
        key: str,
        *,
        model: str,
        stage: str,
        template_sha: str,
        request: dict[str, Any],
        response: dict[str, Any],
        usage: dict[str, Any],
    ) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    model,
                    stage,
                    template_sha,
                    json.dumps(request, sort_keys=True, ensure_ascii=False),
                    json.dumps(response, sort_keys=True, ensure_ascii=False),
                    json.dumps(usage, sort_keys=True),
                    time.time(),
                ),
            )

    def __len__(self) -> int:
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
