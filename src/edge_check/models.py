"""Core data model: one settled (or unsettled) prediction-market trade."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# If a row gives both `price` and `decimal_odds`, they must agree to within this many
# probability points (odds are commonly rounded to 2 decimals, e.g. 2.35 -> 0.42553).
PRICE_ODDS_TOLERANCE = Decimal("0.005")

Segment = Literal["backtest", "live"]


class Trade(BaseModel):
    """A single binary-outcome bet.

    ``stake`` is the amount risked. Buying at contract price ``p`` (0 < p < 1) means each
    contract costs ``p`` and pays 1 if it wins, so a winning stake returns ``stake / p``.
    Decimal odds ``o`` are the same thing with ``p = 1 / o``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_id: str = Field(min_length=1)
    placed_at: datetime
    settled_at: datetime | None = None
    market: str = Field(min_length=1)
    side: str = Field(min_length=1)
    stake: Decimal = Field(gt=0)
    price: Decimal = Field(gt=0, lt=1)
    decimal_odds: Decimal | None = Field(default=None, gt=1)
    fee: Decimal = Field(default=Decimal(0), ge=0)
    won: bool | None = None
    segment: Segment = "live"

    @model_validator(mode="before")
    @classmethod
    def _price_from_odds(cls, data: object) -> object:
        if isinstance(data, dict):
            d: dict[str, object] = {str(k): v for k, v in data.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            odds = d.get("decimal_odds")
            if d.get("price") in (None, "") and odds not in (None, ""):
                try:
                    o = Decimal(str(odds))
                except Exception:
                    return d  # let field validation report the bad odds value
                if o > 1:
                    d["price"] = Decimal(1) / o
            return d
        return data

    @field_validator("placed_at", "settled_at")
    @classmethod
    def _assume_utc(cls, v: datetime | None) -> datetime | None:
        # Naive timestamps are interpreted as UTC (documented in README / template CSV).
        if v is not None and v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        return v.astimezone(UTC) if v is not None else None

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.decimal_odds is not None:
            implied = Decimal(1) / self.decimal_odds
            if abs(implied - self.price) > PRICE_ODDS_TOLERANCE:
                raise ValueError(
                    f"price {self.price} disagrees with decimal_odds {self.decimal_odds} "
                    f"(implied price {implied:.4f})"
                )
        if self.settled_at is not None and self.settled_at < self.placed_at:
            raise ValueError("settled_at is earlier than placed_at")
        return self

    @property
    def settled(self) -> bool:
        return self.won is not None

    @property
    def payout_if_won(self) -> Decimal:
        """Gross amount returned on a win (stake included)."""
        return self.stake / self.price

    @property
    def pnl(self) -> Decimal | None:
        """Net profit after fees; ``None`` while unsettled."""
        if self.won is None:
            return None
        gross = self.payout_if_won - self.stake if self.won else -self.stake
        return gross - self.fee
