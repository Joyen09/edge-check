"""Phase 4: Kalshi demo. All API data comes from recorded responses in tests/fixtures/kalshi."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from edge_check.cli import app
from edge_check.kalshi.client import CacheMiss, KalshiClient
from edge_check.kalshi.demo import run_demo
from edge_check.kalshi.fees import QuadraticFeeModel, net_fee
from edge_check.kalshi.strategy import (
    Candle,
    LookAheadError,
    MarketInfo,
    Params,
    PointInTimeView,
    TapeTrade,
    decide,
)

FIXTURES = Path(__file__).parent / "fixtures" / "kalshi"
RANGES = [
    (datetime(2026, 11, 20, tzinfo=UTC), datetime(2026, 11, 21, 23, 59, 59, tzinfo=UTC)),  # live
    (datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 2, 23, 59, 59, tzinfo=UTC)),  # historical
]


# --- fees --------------------------------------------------------------------------------
def test_fee_rounding_matches_docs_example() -> None:
    # docs.kalshi.com/getting_started/fee_rounding, "FCM-cleared fill"
    assert net_fee(Decimal("-0.055"), Decimal("0.00363825")) == Decimal("0.005")


def test_fee_model_not_applied_without_coefficient() -> None:
    m = QuadraticFeeModel()
    assert not m.applied and m.fee(Decimal(100), Decimal("0.4")) == 0
    assert "NOT APPLIED" in m.describe()


def test_fee_model_is_quadratic_in_price() -> None:
    m = QuadraticFeeModel(coefficient=Decimal("0.01"))
    # 100 contracts at 0.50: model fee 0.01*100*0.25 = 0.25; cost 50.00 is on the cent grid
    assert m.fee(Decimal(100), Decimal("0.5")) == Decimal("0.25")
    assert m.fee(Decimal(100), Decimal("0.1")) < m.fee(Decimal(100), Decimal("0.5"))


# --- look-ahead ----------------------------------------------------------------------------
T0 = datetime(2026, 11, 20, 20, 0, tzinfo=UTC)
MARKETS = [
    MarketInfo("EV-A", "EV", "A", "A wins", T0 + timedelta(hours=6)),
    MarketInfo("EV-B", "EV", "B", "B wins", T0 + timedelta(hours=6)),
]


def _c(end: datetime, ask: str) -> Candle:
    return Candle(end, Decimal(ask) - Decimal("0.01"), Decimal(ask), Decimal(1000))


def test_decide_uses_only_past_data() -> None:
    candles = {
        "EV-A": [_c(T0 - timedelta(hours=1), "0.40"), _c(T0, "0.10")],  # the T0 candle is "future"
        "EV-B": [_c(T0 - timedelta(hours=1), "0.62")],
    }
    tape = {"EV-A": [TapeTrade(T0 - timedelta(minutes=5), Decimal(500), Decimal("0.4"))]}
    view = PointInTimeView.build(T0, candles, tape)
    d = decide(MARKETS, view, Params())
    assert d is not None
    assert d.market.ticker == "EV-A" and d.ask == Decimal("0.40")  # not the leaked 0.10
    assert d.filled_contracts == Decimal("50.00")  # 10% of 500 recent contracts
    assert d.intended_contracts == Decimal("250.00")


def test_leaky_view_fails_loudly() -> None:
    """A view that was not built through PointInTimeView.build (i.e. leaks) must raise."""
    leaky = PointInTimeView(
        as_of=T0,
        candles={"EV-A": [_c(T0, "0.40")], "EV-B": [_c(T0 - timedelta(hours=1), "0.62")]},
        tape={},
    )
    with pytest.raises(LookAheadError, match="not before decision time"):
        decide(MARKETS, leaky, Params())
    leaky_tape = PointInTimeView(
        as_of=T0,
        candles={k: [_c(T0 - timedelta(hours=1), a)] for k, a in (("EV-A", "0.4"), ("EV-B", ".6"))},
        tape={"EV-A": [TapeTrade(T0 + timedelta(minutes=1), Decimal(5), Decimal("0.4"))]},
    )
    with pytest.raises(LookAheadError):
        decide(MARKETS, leaky_tape, Params())


def test_stale_quotes_and_price_band() -> None:
    old = {k: [_c(T0 - timedelta(hours=5), a)] for k, a in (("EV-A", "0.4"), ("EV-B", "0.62"))}
    assert decide(MARKETS, PointInTimeView.build(T0, old, {}), Params()) is None
    fav = {k: [_c(T0 - timedelta(hours=1), a)] for k, a in (("EV-A", "0.2"), ("EV-B", "0.82"))}
    assert decide(MARKETS, PointInTimeView.build(T0, fav, {}), Params()) is None


# --- client --------------------------------------------------------------------------------
def test_offline_cache_miss(tmp_path: Path) -> None:
    with pytest.raises(CacheMiss):
        KalshiClient(tmp_path, offline=True).cutoff()


def test_live_historical_routing_and_paging(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.url.path}?{req.url.query.decode()}")
        path = req.url.path.removeprefix("/trade-api/v2")
        if path == "/historical/cutoff":
            return httpx.Response(
                200,
                json={
                    "market_settled_ts": "2026-10-02T00:00:00Z",
                    "trades_created_ts": "2026-10-02T00:00:00Z",
                },
            )
        mk = {"event_ticker": "E", "close_time": "2026-10-01T03:00:00Z"}
        if path == "/historical/markets":
            if "cursor=c2" in str(req.url):
                return httpx.Response(200, json={"markets": [{**mk, "ticker": "H2"}], "cursor": ""})
            return httpx.Response(200, json={"markets": [{**mk, "ticker": "H1"}], "cursor": "c2"})
        if path == "/markets":
            live = {**mk, "ticker": "L1", "close_time": "2026-10-05T03:00:00Z"}
            return httpx.Response(200, json={"markets": [live], "cursor": None})
        return httpx.Response(404)

    c = KalshiClient(tmp_path, transport=httpx.MockTransport(handler), min_interval_s=0)
    sep, octo = datetime(2026, 9, 1, tzinfo=UTC), datetime(2026, 10, 31, tzinfo=UTC)
    got = c.settled_markets("S", sep, octo)
    assert [m["ticker"] for m in got] == ["H1", "H2", "L1"]
    assert any(s.startswith("/trade-api/v2/historical/markets") for s in seen)
    assert any(s.startswith("/trade-api/v2/markets?") and "status=settled" in s for s in seen)
    # Second call is served entirely from the gzipped cache.
    n = len(seen)
    c2 = KalshiClient(tmp_path, offline=True)
    assert [m["ticker"] for m in c2.settled_markets("S", sep, octo)] == ["H1", "H2", "L1"]
    assert len(seen) == n


# --- demo end-to-end from recorded data -----------------------------------------------------
@pytest.mark.parametrize(("start", "end"), RANGES)
def test_demo_from_recorded_data(start: datetime, end: datetime) -> None:
    res = run_demo(KalshiClient(FIXTURES, offline=True), "KXNBAGAME", start, end)
    assert res.trades, "fixture range should produce trades"
    h = res.hygiene
    assert h.lookahead_checks > 0
    for d in res.decisions:
        assert Decimal("0.30") <= d.ask <= Decimal("0.45")
        assert d.filled_contracts <= d.intended_contracts
    for t in res.trades:
        assert t.settled_at is not None and t.settled_at > t.placed_at
    assert {t.segment for t in res.trades} <= {"backtest", "live"}
    assert h.n_in_sample + h.n_out_of_sample == len(res.trades)


def test_demo_twice_from_cache_is_identical(tmp_path: Path) -> None:
    outs: list[str] = []
    for i in range(2):
        md = tmp_path / f"r{i}.md"
        csv = tmp_path / f"t{i}.csv"
        res = CliRunner().invoke(
            app,
            [
                "kalshi-demo",
                "--series",
                "KXNBAGAME",
                "--from",
                "2026-11-20",
                "--to",
                "2026-11-21",
                "--cache-dir",
                str(FIXTURES),
                "--offline",
                "--md",
                str(md),
                "--csv",
                str(csv),
            ],
        )
        assert res.exit_code == 0, res.output
        outs.append(md.read_text().replace(f"r{i}_charts", "CHARTS") + csv.read_text())
    assert outs[0] == outs[1]
    assert "Backtest hygiene" in outs[0] and "In-sample vs out-of-sample" in outs[0]


def test_fixture_cache_is_valid_json() -> None:
    import gzip

    files = list(FIXTURES.rglob("*.json.gz"))
    assert files
    for f in files[:20]:
        with gzip.open(f, "rt") as fh:
            assert "response" in json.load(fh)
