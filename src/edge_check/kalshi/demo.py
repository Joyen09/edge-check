"""Build a trade log from Kalshi public data with the naive strategy, plus hygiene checks."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

from edge_check.kalshi.client import Json, KalshiClient, parse_dt
from edge_check.kalshi.fees import QuadraticFeeModel
from edge_check.kalshi.strategy import (
    Candle,
    Decision,
    MarketInfo,
    Params,
    PointInTimeView,
    TapeTrade,
    decide,
    decision_time,
)
from edge_check.models import Segment, Trade


def _dec(x: Any) -> Decimal | None:
    if x is None or x == "":
        return None
    return Decimal(str(x))


def parse_candle(c: Json) -> Candle:
    """Live candles use ``close_dollars``/``volume_fp``; historical ones (observed
    2026-12-01 on /historical/markets/{ticker}/candlesticks) use ``close``/``volume``."""

    def close(side: str) -> Decimal | None:
        block = cast(Json, c.get(side) or {})
        return _dec(block.get("close_dollars", block.get("close")))

    return Candle(
        end_ts=datetime.fromtimestamp(int(c["end_period_ts"]), tz=UTC),
        yes_bid=close("yes_bid"),
        yes_ask=close("yes_ask"),
        volume=_dec(c.get("volume_fp", c.get("volume"))) or Decimal(0),
    )


def parse_trade(t: Json) -> TapeTrade:
    return TapeTrade(
        created=parse_dt(t["created_time"]),
        count=_dec(t.get("count_fp")) or Decimal(0),
        yes_price=_dec(t.get("yes_price_dollars")) or Decimal(0),
    )


def market_info(m: Json) -> MarketInfo:
    return MarketInfo(
        ticker=m["ticker"],
        event_ticker=m["event_ticker"],
        team=m.get("yes_sub_title") or m["ticker"],
        title=m.get("title") or m["event_ticker"],
        scheduled_close=parse_dt(m.get("expected_expiration_time") or m["close_time"]),
    )


@dataclass
class Hygiene:
    fee_model: str
    fees_applied: bool
    fill_model: str
    events_seen: int = 0
    signals: int = 0
    lookahead_checks: int = 0
    intended_contracts: Decimal = Decimal(0)
    filled_contracts: Decimal = Decimal(0)
    unfilled_signals: int = 0
    oos_fraction: float = 0.7
    split_at: datetime | None = None
    n_in_sample: int = 0
    n_out_of_sample: int = 0
    notes: list[str] = field(default_factory=lambda: [])

    @property
    def fill_pct(self) -> float | None:
        if self.intended_contracts == 0:
            return None
        return float(self.filled_contracts / self.intended_contracts)


@dataclass
class DemoResult:
    trades: list[Trade]
    decisions: list[Decision]
    hygiene: Hygiene


def run_demo(
    client: KalshiClient,
    series: str,
    start: datetime,
    end: datetime,
    params: Params | None = None,
    fee_coefficient: Decimal | None = None,
    oos_fraction: float = 0.7,
) -> DemoResult:
    p = params or Params()
    s = client.series(series)
    fees = QuadraticFeeModel(
        coefficient=fee_coefficient, multiplier=Decimal(str(s.get("fee_multiplier", 1)))
    )
    hyg = Hygiene(
        fee_model=f"{s.get('fee_type', '?')}: {fees.describe()}",
        fees_applied=fees.applied,
        fill_model="buy YES at the ask (close of the last hourly yes_ask candle before the "
        "decision); never at mid or last trade",
        oos_fraction=oos_fraction,
    )

    by_event: dict[str, list[Json]] = defaultdict(list)
    for m in client.settled_markets(series, start, end):
        by_event[m["event_ticker"]].append(m)

    decisions: list[Decision] = []
    trades: list[Trade] = []
    for event, raw in sorted(by_event.items()):
        if len(raw) != 2 or any(m.get("result") not in ("yes", "no") for m in raw):
            continue  # not a clean two-team game market
        hyg.events_seen += 1
        infos = [market_info(m) for m in raw]
        when = decision_time(infos, p)
        lookback = p.max_quote_age + timedelta(hours=1)
        candles = {
            mi.ticker: [
                parse_candle(c) for c in client.candlesticks(series, m, when - lookback, when)
            ]
            for mi, m in zip(infos, raw, strict=True)
        }
        # Tape is fetched only for the window the liquidity check reads.
        tape = {
            mi.ticker: [
                parse_trade(t) for t in client.trades(mi.ticker, when - p.liquidity_window, when)
            ]
            for mi in infos
        }
        view = PointInTimeView.build(when, candles, tape)
        d = decide(infos, view, p)
        if d is None:
            continue
        hyg.signals += 1
        hyg.lookahead_checks += d.checks
        hyg.intended_contracts += d.intended_contracts
        hyg.filled_contracts += d.filled_contracts
        decisions.append(d)
        if d.filled_contracts <= 0:
            hyg.unfilled_signals += 1
            continue
        outcome = next(m for m in raw if m["ticker"] == d.market.ticker)
        settled = parse_dt(outcome.get("settlement_ts") or outcome["close_time"])
        trades.append(
            Trade(
                trade_id=d.market.ticker,
                placed_at=d.placed_at,
                settled_at=max(settled, d.placed_at),
                market=f"{event}: {d.market.title}",
                side=d.market.team,
                stake=d.filled_contracts * d.ask,
                price=d.ask,
                fee=fees.fee(d.filled_contracts, d.ask),
                won=outcome["result"] == "yes",
            )
        )

    trades = split_out_of_sample(trades, oos_fraction, hyg)
    return DemoResult(trades=trades, decisions=decisions, hygiene=hyg)


def split_out_of_sample(trades: Sequence[Trade], fraction: float, hyg: Hygiene) -> list[Trade]:
    """Label the first ``fraction`` of trades (by time) 'backtest' (in-sample), rest 'live'."""
    ordered = sorted(trades, key=lambda t: (t.placed_at, t.trade_id))
    k = math.ceil(len(ordered) * fraction)
    out: list[Trade] = []
    for i, t in enumerate(ordered):
        seg: Segment = "backtest" if i < k else "live"
        out.append(t.model_copy(update={"segment": seg}))
    hyg.n_in_sample, hyg.n_out_of_sample = k, len(ordered) - k
    hyg.split_at = ordered[k].placed_at if 0 < k < len(ordered) else None
    return out


def hygiene_section(res: DemoResult) -> dict[str, Any]:
    """Report section summarising the backtest-hygiene checks."""
    from edge_check.grade import grade, pp
    from edge_check.metrics import Config, analyze
    from edge_check.report import Row

    h = res.hygiene
    fill = "n/a" if h.fill_pct is None else f"{h.fill_pct:.0%}"

    def sub_grade(seg: Segment) -> str:
        sub = [t for t in res.trades if t.segment == seg]
        if not sub:
            return "no trades"
        a = analyze(sub, Config(n_boot=2_000))
        return f"grade {grade(a).letter}, edge {pp(a.edge.edge)} over {a.edge.n} trades"

    split = h.split_at.strftime("%Y-%m-%d %H:%M UTC") if h.split_at else "n/a"
    return {
        "title": "Backtest hygiene",
        "warning": "" if h.fees_applied else f"Fees not applied: {h.fee_model}",
        "rows": [
            Row(
                "Look-ahead",
                f"{h.lookahead_checks:,} checks passed",
                "Every candle and trade the strategy read was verified to be stamped strictly "
                "before its decision time; any violation stops the run with an error. "
                "Decisions are anchored on the game's scheduled close, not the actual "
                "(early) close, which is only known after the game.",
            ),
            Row("Fill price", "ask", h.fill_model + "."),
            Row("Fees", "applied" if h.fees_applied else "NOT applied", h.fee_model + "."),
            Row(
                "Liquidity",
                f"{fill} of intended size",
                f"Each order was capped at a share of the volume traded in the hour before "
                f"the decision: {h.filled_contracts:,.2f} of {h.intended_contracts:,.2f} "
                f"intended contracts could fill; {h.unfilled_signals} of {h.signals} "
                f"signals could not fill at all.",
            ),
            Row(
                "Out-of-sample split",
                f"{h.oos_fraction:.0%} / {1 - h.oos_fraction:.0%}",
                f"Trades before {split} are in-sample ({h.n_in_sample}), the rest "
                f"out-of-sample ({h.n_out_of_sample}).",
            ),
            Row("In-sample", sub_grade("backtest"), "Graded on the earlier trades only."),
            Row("Out-of-sample", sub_grade("live"), "Graded on the later trades only."),
        ],
    }
