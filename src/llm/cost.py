"""Cost meter and budget cap for LLM calls, ported from SatIR (owner's other project).

Every attempt that reached the model is written to the `calls` ledger table (same SQLite file as
the cache) with its tokens (prompt / completion / reasoning / provider-cached) and HK$. Cache hits
are logged too, as status `hit` and HK$0.

Budget: before sending, the client asks `reserve(estimate)`. The estimate is the worst case for the
output (`max_tokens` at the output price). Spent + open reservations + estimate must stay
within `budget_hkd`, else `BudgetExceeded` and nothing is sent. The reservation is released when the
real cost is recorded, so parallel threads cannot jointly overshoot. Reservations are per process.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                 REAL NOT NULL,
    stage              TEXT NOT NULL,
    model              TEXT NOT NULL,
    cache_key          TEXT NOT NULL,
    status             TEXT NOT NULL,      -- ok | hit | length | empty
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens   INTEGER NOT NULL DEFAULT 0,
    cached_tokens      INTEGER NOT NULL DEFAULT 0,
    cost_hkd           REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS calls_stage ON calls(stage);
"""


class BudgetExceeded(RuntimeError):
    """Sending this call could take total spend past `budget_hkd`. Nothing was sent."""


@dataclass(frozen=True)
class Price:
    """US$ per 1M tokens."""

    price_in: float
    price_out: float
    price_cached_in: float | None = None

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "Price":
        return cls(
            float(model_cfg["price_in"]),
            float(model_cfg["price_out"]),
            None if model_cfg.get("price_cached_in") is None else float(model_cfg["price_cached_in"]),
        )


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes reasoning tokens (billed as output)
    reasoning_tokens: int = 0
    cached_tokens: int = 0

    @classmethod
    def from_response(cls, usage: dict[str, Any] | None) -> "Usage":
        """Read an OpenAI-style `usage` object, tolerating the fields New API / DeepSeek / GLM add."""
        u = usage or {}
        details = u.get("completion_tokens_details") or {}
        prompt_details = u.get("prompt_tokens_details") or {}
        cached = prompt_details.get("cached_tokens")
        if cached is None:
            cached = u.get("prompt_cache_hit_tokens", 0)
        return cls(
            int(u.get("prompt_tokens") or 0),
            int(u.get("completion_tokens") or 0),
            int(details.get("reasoning_tokens") or 0),
            int(cached or 0),
        )


def cost_hkd(usage: Usage, price: Price, hkd_per_usd: float) -> float:
    cached_price = price.price_in if price.price_cached_in is None else price.price_cached_in
    uncached = max(usage.prompt_tokens - usage.cached_tokens, 0)
    usd = (
        uncached * price.price_in
        + usage.cached_tokens * cached_price
        + usage.completion_tokens * price.price_out
    ) / 1_000_000
    return usd * hkd_per_usd


def estimate_hkd(max_tokens: int, price: Price, hkd_per_usd: float) -> float:
    """Worst-case output cost of one call: `max_tokens` at the output price."""
    return max_tokens * price.price_out / 1_000_000 * hkd_per_usd


class CostLedger:
    def __init__(self, path: str | Path, budget_hkd: float):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_hkd = float(budget_hkd)
        self._lock = threading.Lock()
        self._reserved = 0.0
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def spent_hkd(self) -> float:
        with self._connect() as con:
            return float(con.execute("SELECT COALESCE(SUM(cost_hkd), 0) FROM calls").fetchone()[0])

    def would_exceed(self, estimate_hkd: float) -> bool:
        return self.spent_hkd() + self._reserved + estimate_hkd > self.budget_hkd

    def reserve(self, estimate_hkd: float) -> float:
        """Hold `estimate_hkd` against the budget, or raise BudgetExceeded. Returns the amount held."""
        with self._lock:
            spent = self.spent_hkd()
            if spent + self._reserved + estimate_hkd > self.budget_hkd:
                raise BudgetExceeded(
                    f"call refused: spent HK${spent:.4f} + reserved HK${self._reserved:.4f} "
                    f"+ worst case HK${estimate_hkd:.4f} > budget HK${self.budget_hkd:.2f}"
                )
            self._reserved += estimate_hkd
            return estimate_hkd

    def release(self, amount: float) -> None:
        with self._lock:
            self._reserved = max(self._reserved - amount, 0.0)

    def record(
        self, *, stage: str, model: str, cache_key: str, status: str, usage: Usage, cost: float
    ) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT INTO calls (ts, stage, model, cache_key, status, prompt_tokens, "
                "completion_tokens, reasoning_tokens, cached_tokens, cost_hkd) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    stage,
                    model,
                    cache_key,
                    status,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.reasoning_tokens,
                    usage.cached_tokens,
                    cost,
                ),
            )

    def summary(self, stage_prefix: str | None = None) -> list[dict[str, Any]]:
        """Per (stage, model): calls, cache hits, token sums and HK$."""
        sql = (
            "SELECT stage, model, SUM(status != 'hit'), SUM(status = 'hit'), SUM(prompt_tokens), "
            "SUM(completion_tokens), SUM(reasoning_tokens), SUM(cached_tokens), SUM(cost_hkd) "
            "FROM calls {where} GROUP BY stage, model ORDER BY stage, model"
        )
        args: tuple[Any, ...] = ()
        where = ""
        if stage_prefix:
            where = "WHERE substr(stage, 1, ?) = ?"
            args = (len(stage_prefix), stage_prefix)
        with self._connect() as con:
            rows = con.execute(sql.format(where=where), args).fetchall()
        keys = ("stage", "model", "calls", "hits", "prompt", "completion", "reasoning", "cached", "hkd")
        return [dict(zip(keys, r)) for r in rows]
