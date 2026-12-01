"""A deliberately naive example strategy, plus the point-in-time plumbing that keeps it honest.

Strategy (NOT a recommendation; it exists to exercise the checks):
    For each game (event) with two team markets, at ``hours_before`` hours before the game's
    *scheduled* close, look at the latest hourly candle of each market that ended strictly
    before that moment. Buy YES on the cheaper team (the underdog) if its ask is in
    [price_low, price_high].

Why the *scheduled* close (``expected_expiration_time``) and not ``close_time``? Game markets
close early once a winner is declared, so the actual close time is only known after the
game; anchoring the decision on it would leak the game's length into the decision time.

Look-ahead guard: the strategy only ever sees a ``PointInTimeView`` built for its decision
time, which drops every candle/trade stamped at or after that time and never carries the
market's result. ``decide`` re-checks each timestamp it uses and raises ``LookAheadError``
if anything is not strictly earlier than the decision time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_FLOOR, Decimal


class LookAheadError(AssertionError):
    """Raised when a decision would use information stamped at/after its own time."""


@dataclass(frozen=True)
class MarketInfo:
    """What the strategy may know about a market before it settles (no result!)."""

    ticker: str
    event_ticker: str
    team: str
    title: str
    scheduled_close: datetime


@dataclass(frozen=True)
class Candle:
    end_ts: datetime  # inclusive end of the period (docs: end_period_ts)
    yes_bid: Decimal | None
    yes_ask: Decimal | None
    volume: Decimal


@dataclass(frozen=True)
class TapeTrade:
    created: datetime
    count: Decimal
    yes_price: Decimal


@dataclass(frozen=True)
class PointInTimeView:
    as_of: datetime
    candles: Mapping[str, Sequence[Candle]]
    tape: Mapping[str, Sequence[TapeTrade]]

    @classmethod
    def build(
        cls,
        as_of: datetime,
        candles: Mapping[str, Sequence[Candle]],
        tape: Mapping[str, Sequence[TapeTrade]],
    ) -> PointInTimeView:
        return cls(
            as_of,
            {k: [c for c in v if c.end_ts < as_of] for k, v in candles.items()},
            {k: [t for t in v if t.created < as_of] for k, v in tape.items()},
        )

    def check(self, stamp: datetime, what: str) -> None:
        if not stamp < self.as_of:
            raise LookAheadError(
                f"{what} stamped {stamp.isoformat()} is not before decision time "
                f"{self.as_of.isoformat()}"
            )


@dataclass(frozen=True)
class Params:
    hours_before: float = 6.0
    price_low: Decimal = Decimal("0.30")
    price_high: Decimal = Decimal("0.45")
    max_quote_age: timedelta = timedelta(hours=2)
    stake: Decimal = Decimal(100)
    participation: Decimal = Decimal("0.10")  # max share of recent volume we assume we get
    liquidity_window: timedelta = timedelta(hours=1)


@dataclass(frozen=True)
class Decision:
    market: MarketInfo
    placed_at: datetime
    ask: Decimal  # fill price: we cross the spread and pay the ask
    intended_contracts: Decimal
    filled_contracts: Decimal
    recent_volume: Decimal
    checks: int = field(default=0)  # timestamps verified < placed_at


def decision_time(markets: Sequence[MarketInfo], p: Params) -> datetime:
    return min(m.scheduled_close for m in markets) - timedelta(hours=p.hours_before)


def decide(markets: Sequence[MarketInfo], view: PointInTimeView, p: Params) -> Decision | None:
    checks = 0
    quotes: list[tuple[Decimal, MarketInfo]] = []
    for m in markets:
        cs = view.candles.get(m.ticker, [])
        for c in cs:
            view.check(c.end_ts, f"candle for {m.ticker}")
            checks += 1
        usable = [c for c in cs if c.yes_ask is not None and 0 < c.yes_ask < 1]
        if not usable:
            continue
        last = max(usable, key=lambda c: c.end_ts)
        if view.as_of - last.end_ts > p.max_quote_age:
            continue  # stale quote: no reliable price at decision time
        assert last.yes_ask is not None
        quotes.append((last.yes_ask, m))
    if len(quotes) < 2:
        return None  # need both sides quoted to know who the underdog is
    ask, dog = min(quotes, key=lambda q: (q[0], q[1].ticker))
    if not (p.price_low <= ask <= p.price_high):
        return None

    window_start = view.as_of - p.liquidity_window
    volume = Decimal(0)
    for t in view.tape.get(dog.ticker, []):
        view.check(t.created, f"trade on {dog.ticker}")
        checks += 1
        if t.created >= window_start:
            volume += t.count
    intended = (p.stake / ask).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    cap = (volume * p.participation).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    return Decision(
        market=dog,
        placed_at=view.as_of,
        ask=ask,
        intended_contracts=intended,
        filled_contracts=min(intended, cap),
        recent_volume=volume,
        checks=checks,
    )
