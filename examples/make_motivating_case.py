"""Generate examples/motivating_case.csv: a SYNTHETIC log with the shape of the case in the
README (163 underdog moneyline bets at decimal odds ~2.3-2.9, 70-93 record, an early hot
streak that peaks mid-season and then fades). No real user's data is used.

    uv run python examples/make_motivating_case.py
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from edge_check.loader import write_trades_csv
from edge_check.models import Trade

N, WINS, HOT, HOT_WINS = 163, 70, 85, 52  # trades, wins, hot-streak length, wins in it
TEAMS = [f"Team {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + ["Team AA", "Team BB", "Team CC"]


def main(seed: int = 32) -> list[Trade]:
    rng = np.random.default_rng(seed)
    # Early streak: 52 of the first 85 win (61%); afterwards 18 of 78 (23%).
    hot_wins = HOT_WINS
    won = np.zeros(N, dtype=bool)
    won[rng.choice(HOT, hot_wins, replace=False)] = True
    won[HOT + rng.choice(N - HOT, WINS - hot_wins, replace=False)] = True
    # Shorter-priced underdogs win a bit more often, as they should.
    odds = np.where(won, rng.uniform(2.3, 2.75, N), rng.uniform(2.4, 2.9, N)).round(2)
    start = datetime(2026, 1, 3, 0, 30, tzinfo=UTC)
    days = np.sort(rng.choice(np.arange(0, 320), N, replace=False))
    trades: list[Trade] = []
    for i in range(N):
        home, away = rng.choice(len(TEAMS), 2, replace=False)
        placed = start + timedelta(days=int(days[i]))
        trades.append(
            Trade(
                trade_id=f"m{i + 1:03d}",
                placed_at=placed,
                settled_at=placed + timedelta(hours=3),
                market=f"NBA: {TEAMS[away]} vs {TEAMS[home]}",
                side=TEAMS[away],
                stake=Decimal(100),
                price=(Decimal(1) / Decimal(str(odds[i]))).quantize(Decimal("0.000001")),
                decimal_odds=Decimal(str(odds[i])),
                won=bool(won[i]),
            )
        )
    return trades


if __name__ == "__main__":
    out = Path(__file__).with_name("motivating_case.csv")
    write_trades_csv(main(), out)
    print(f"wrote {out}")
