"""Read-only client for Kalshi's public market-data endpoints (no API key, no auth).

Endpoints and the live/historical split are documented at
https://docs.kalshi.com/getting_started/historical_data (verified 2026-12-01):

* ``GET /historical/cutoff`` -> ``market_settled_ts``, ``trades_created_ts`` ...
* Markets (and their candlesticks) that settled before ``market_settled_ts`` are only
  available via ``GET /historical/markets`` and ``GET /historical/markets/{ticker}/candlesticks``.
* Trades created before ``trades_created_ts`` are only available via ``GET /historical/trades``.

Every response is cached to ``<cache_dir>/<endpoint>/<sha256>.json.gz`` keyed on the path and
query, so a second run (or ``offline=True``) reproduces the first exactly.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import httpx

# https://docs.kalshi.com/api-reference (servers: "Production Trade API server")
DEFAULT_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
PAGE_LIMIT = 1000  # documented maximum page size for markets and trades

Json = dict[str, Any]


class CacheMiss(RuntimeError):
    pass


def ts(dt: datetime) -> int:
    return int(dt.timestamp())


class KalshiClient:
    def __init__(
        self,
        cache_dir: Path | str = "data",
        *,
        base_url: str = DEFAULT_BASE_URL,
        offline: bool = False,
        transport: httpx.BaseTransport | None = None,
        min_interval_s: float = 0.06,
        max_retries: int = 5,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.base_url = base_url.rstrip("/")
        self.offline = offline
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._http: httpx.Client | None = None
        self._transport = transport
        self._last = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    # -- plumbing ------------------------------------------------------------------------
    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                base_url=self.base_url,
                timeout=30.0,
                transport=self._transport,
                headers={"User-Agent": "edge-check (read-only research tool)"},
            )
        return self._http

    def close(self) -> None:
        if self._http is not None:
            self._http.close()

    def _cache_path(self, path: str, params: dict[str, Any]) -> Path:
        key = json.dumps({"path": path, "params": params}, sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        slug = path.strip("/").split("/")[0] or "root"
        if path.startswith("/historical/"):
            slug = "historical_" + path.strip("/").split("/")[1]
        elif "candlesticks" in path:
            slug = "candlesticks"
        return self.cache_dir / slug / f"{digest}.json.gz"

    def get(self, path: str, params: dict[str, Any] | None = None) -> Json:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        cpath = self._cache_path(path, params)
        if cpath.exists():
            self.cache_hits += 1
            with gzip.open(cpath, "rt", encoding="utf-8") as fh:
                return cast(Json, json.load(fh)["response"])
        if self.offline:
            raise CacheMiss(f"not cached (offline mode): GET {path} {params}")
        data = self._fetch(path, params)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 keeps the gzip bytes identical across runs.
        with (
            open(cpath, "wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        ):
            payload = {"request": {"path": path, "params": params}, "response": data}
            gz.write(json.dumps(payload, sort_keys=True).encode("utf-8"))
        return data

    def _fetch(self, path: str, params: dict[str, Any]) -> Json:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self._client().get(path, params=params)
            self.requests_made += 1
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    resp.raise_for_status()
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            return cast(Json, resp.json())
        raise RuntimeError("unreachable")

    def _paged(self, path: str, key: str, params: dict[str, Any]) -> Iterator[Json]:
        cursor: str | None = None
        while True:
            page = self.get(path, {**params, "limit": PAGE_LIMIT, "cursor": cursor})
            yield from cast(list[Json], page.get(key) or [])
            cursor = cast(str | None, page.get("cursor")) or None
            if not cursor:
                return

    # -- endpoints -----------------------------------------------------------------------
    def cutoff(self) -> Json:
        return self.get("/historical/cutoff")

    def series(self, series_ticker: str) -> Json:
        return cast(Json, self.get(f"/series/{series_ticker}")["series"])

    def settled_markets(self, series_ticker: str, start: datetime, end: datetime) -> list[Json]:
        """Settled markets whose close_time is in [start, end], from live and/or historical."""
        cut = parse_dt(cast(str, self.cutoff()["market_settled_ts"]))
        out: dict[str, Json] = {}
        if end >= cut or start >= cut:
            for m in self._paged(
                "/markets",
                "markets",
                {
                    "series_ticker": series_ticker,
                    "status": "settled",
                    "min_close_ts": ts(start),
                    "max_close_ts": ts(end),
                },
            ):
                out[m["ticker"]] = m
        if start < cut:
            # /historical/markets has no close-time filter: page the series, filter here.
            for m in self._paged(
                "/historical/markets", "markets", {"series_ticker": series_ticker}
            ):
                close = parse_dt(m["close_time"])
                if start <= close <= end:
                    out.setdefault(m["ticker"], m)
        return sorted(out.values(), key=lambda m: (m["close_time"], m["ticker"]))

    def candlesticks(
        self, series_ticker: str, market: Json, start: datetime, end: datetime, period: int = 60
    ) -> list[Json]:
        cut = parse_dt(cast(str, self.cutoff()["market_settled_ts"]))
        settled = parse_dt(market.get("settlement_ts") or market["close_time"])
        ticker = market["ticker"]
        params = {"start_ts": ts(start), "end_ts": ts(end), "period_interval": period}
        if settled < cut:
            path = f"/historical/markets/{ticker}/candlesticks"
        else:
            path = f"/series/{series_ticker}/markets/{ticker}/candlesticks"
        return cast(list[Json], self.get(path, params).get("candlesticks") or [])

    def trades(self, ticker: str, start: datetime, end: datetime) -> list[Json]:
        """Trades with created_time in [start, end) from live and/or historical endpoints."""
        cut = parse_dt(cast(str, self.cutoff()["trades_created_ts"]))
        params = {"ticker": ticker, "min_ts": ts(start), "max_ts": ts(end)}
        out: dict[str, Json] = {}
        if start < cut:
            for t in self._paged("/historical/trades", "trades", params):
                out[t["trade_id"]] = t
        if end >= cut:
            for t in self._paged("/markets/trades", "trades", params):
                out.setdefault(t["trade_id"], t)
        return sorted(out.values(), key=lambda t: (t["created_time"], t["trade_id"]))


def parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))
