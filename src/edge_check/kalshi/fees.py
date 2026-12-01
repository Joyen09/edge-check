"""Configurable Kalshi fee model.

Sources (checked 2026-12-01):

* Series fee structure: ``GET /series/{series_ticker}`` returns ``fee_type`` and
  ``fee_multiplier``. Per https://docs.kalshi.com/api-reference/market/get-series,
  "'quadratic' is described by the General Trading Fees Table, 'quadratic_with_maker_fees'
  is described by the General Trading Fees Table with maker fees described in the Maker
  Fees section ... Fee structures can be found at https://kalshi.com/docs/kalshi-fee-schedule.pdf".
  ``KXNBAGAME`` reported ``fee_type=quadratic_with_maker_fees``, ``fee_multiplier=1``.
* Rounding: https://docs.kalshi.com/getting_started/fee_rounding - trade fee rounded up to
  $0.000001, then a rounding fee realigns the balance to $0.01 (non-direct members).

NOT verified: the fee schedule PDF itself (it refused automated download), so the coefficient
of the General Trading Fees Table is deliberately *not* hard-coded. Pass it explicitly
(``--fee-coefficient``) after reading the current PDF. Without it, fees are reported as
not applied. The quadratic shape ``coefficient * multiplier * C * P * (1 - P)`` is likewise an
assumption to confirm against that table.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

SIX_DP = Decimal("0.000001")
NON_DIRECT_PRECISION = Decimal("0.01")


@dataclass(frozen=True)
class QuadraticFeeModel:
    coefficient: Decimal | None = None
    multiplier: Decimal = Decimal(1)
    balance_precision: Decimal = NON_DIRECT_PRECISION

    @property
    def applied(self) -> bool:
        return self.coefficient is not None

    def describe(self) -> str:
        if self.coefficient is None:
            return (
                "NOT APPLIED: no fee coefficient supplied (verify the General Trading Fees "
                "Table in kalshi.com/docs/kalshi-fee-schedule.pdf and pass --fee-coefficient)"
            )
        return (
            f"taker fee = ceil_6dp({self.coefficient} x {self.multiplier} x C x P x (1-P)), "
            f"balance aligned to ${self.balance_precision} (docs: fee_rounding)"
        )

    def fee(self, contracts: Decimal, price: Decimal) -> Decimal:
        """Total fee (trade fee + rounding fee) for buying ``contracts`` YES at ``price``."""
        if self.coefficient is None or contracts <= 0:
            return Decimal(0)
        model_fee = self.coefficient * self.multiplier * contracts * price * (1 - price)
        return net_fee(-contracts * price, model_fee, self.balance_precision)


def net_fee(
    revenue: Decimal, model_fee: Decimal, precision: Decimal = NON_DIRECT_PRECISION
) -> Decimal:
    """Trade fee + rounding fee for one fill, per docs.kalshi.com/getting_started/fee_rounding.

    ``revenue`` is signed (negative for buyers). Single fill, so no accumulator rebate.
    """
    trade_fee = model_fee.quantize(SIX_DP, rounding=ROUND_CEILING)
    change = revenue - trade_fee
    aligned = change.quantize(precision, rounding=ROUND_FLOOR)
    return trade_fee + (change - aligned)
