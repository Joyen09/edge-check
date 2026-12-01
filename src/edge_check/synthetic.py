"""Synthetic trade logs for tests and examples (no real user's data)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from edge_check.models import Segment, Trade


def make_trades(
    prices: Sequence[float] | NDArray[np.float64],
    won: Sequence[bool] | NDArray[np.bool_],
    *,
    stake: float = 100.0,
    fee: float = 0.0,
    start: datetime = datetime(2026, 1, 1, tzinfo=UTC),
    spacing: timedelta = timedelta(hours=12),
    segments: Sequence[Segment] | None = None,
    prefix: str = "t",
) -> list[Trade]:
    out: list[Trade] = []
    for i, (p, w) in enumerate(zip(prices, won, strict=True)):
        placed = start + i * spacing
        out.append(
            Trade(
                trade_id=f"{prefix}{i:05d}",
                placed_at=placed,
                settled_at=placed + timedelta(hours=6),
                market=f"Synthetic market {i}",
                side="YES",
                stake=Decimal(str(stake)),
                price=Decimal(str(round(float(p), 4))),
                fee=Decimal(str(fee)),
                won=bool(w),
                segment=segments[i] if segments is not None else "live",
            )
        )
    return out


def bernoulli_log(
    n: int,
    *,
    edge: float | Sequence[float] = 0.0,
    p_low: float = 0.30,
    p_high: float = 0.60,
    seed: int = 0,
    stake: float = 100.0,
    fee: float = 0.0,
) -> list[Trade]:
    """Prices ~ U(p_low, p_high); each trade wins with probability price + edge."""
    rng = np.random.default_rng(seed)
    p = np.round(rng.uniform(p_low, p_high, n), 4)
    e = np.broadcast_to(np.asarray(edge, dtype=np.float64), (n,))
    won = rng.random(n) < np.clip(p + e, 0, 1)
    return make_trades(p, won, stake=stake, fee=fee)
