"""Grade rubric (A-F). Kept deliberately simple so it can be explained and unit-tested.

Evaluated top to bottom; the first matching rule wins.

F  edge is negative and significant (p_less < alpha), OR the decay flag is on and the
   current edge is below zero. "Current edge" is the live segment's edge when the log has
   both backtest and live trades, otherwise the edge over the second half of the trades.
A  edge significant (p_greater < alpha), n >= 100, no decay or minor decay, and (when
   both segments exist) live edge not below the backtest's 95% CI.
B  edge significant with 30 <= n < 100, or minor decay, or live below the backtest CI.
C  edge significant but n < 30 (too few trades to trust) or the decay flag is on;
   or edge positive but not significant (z >= 1).
D  |z| < 1, or negative but not significant: results consistent with luck.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict
from scipy.stats import norm

from edge_check.metrics import Analysis

Letter = Literal["A", "B", "C", "D", "F"]

VERDICTS: dict[Letter, str] = {
    "A": "Real edge: it beats the market's own odds by more than luck plausibly explains.",
    "B": "Probably a real edge, but with a caveat worth watching.",
    "C": "Promising but unproven: the edge could still be luck.",
    "D": "No evidence of edge: these results are consistent with luck.",
    "F": "Negative edge: it does worse than the market's own odds.",
}
VERDICT_F_DECAY = "Whatever edge it had is gone: results have decayed below the market's odds."


class Grade(BaseModel):
    model_config = ConfigDict(frozen=True)
    letter: Letter
    verdict: str
    reasons: list[str]


def pp(x: float) -> str:
    return f"{x * 100:+.1f}pp"


def _p(x: float) -> str:
    return "p < 0.001" if x < 0.001 else f"p = {x:.3f}"


def grade(a: Analysis) -> Grade:
    e, d, s, g = a.edge, a.decay, a.sample, a.gap
    alpha = a.alpha
    sig_pos = e.p_greater < alpha
    sig_neg = e.p_less < alpha
    decayed = d is not None and d.decayed
    minor = d is not None and d.minor_decay
    gap_below = g is not None and g.live_below_backtest_ci
    if g is not None:
        live_edge, live_name = g.live.edge.edge, "Live edge"
    elif d is not None:
        live_edge, live_name = d.second_half_edge, "Recent edge (second half)"
    else:
        live_edge, live_name = e.edge, "Edge"
    win_rate = e.actual_wins / e.n

    edge_line = (
        f"Won {e.actual_wins} of {e.n} ({win_rate:.1%}); the prices implied "
        f"{e.expected_wins:.1f} wins, an edge of {pp(e.edge)}"
    )
    reasons: list[str] = []

    def decay_reason() -> str:
        assert d is not None
        return (
            f"Edge decayed: first half {pp(d.first_half_edge)}, second half "
            f"{pp(d.second_half_edge)} (halves {_p(d.halves_p)}, trend {_p(d.trend_p)})"
        )

    def gap_reason() -> str:
        assert g is not None
        return (
            f"Live edge {pp(g.live.edge.edge)} is below the backtest's 95% range "
            f"({pp(g.backtest_ci_low)} to {pp(g.backtest_ci_high)})"
        )

    overall_note: str | None = None
    letter: Letter
    if sig_neg:
        letter = "F"
        reasons.append(f"{edge_line} ({_p(e.p_less)} that luck alone does this badly)")
    elif decayed and live_edge < 0:
        letter = "F"
        reasons += [decay_reason(), f"{live_name} is negative ({pp(live_edge)})"]
        overall_note = f"Overall: {edge_line}"
    elif sig_pos:
        reasons.append(f"{edge_line} ({_p(e.p_greater)}: unlikely to be luck)")
        if s.level == "insufficient":
            letter = "C"
            reasons.append(f"Only {s.n} settled trades: far too few to trust any result")
        elif decayed:
            letter = "C"
            reasons.append(decay_reason())
        elif s.level == "small" or minor or gap_below:
            letter = "B"
            if s.level == "small":
                reasons.append(f"Only {s.n} trades (under {100}); the estimate is still noisy")
            if minor:
                assert d is not None
                reasons.append(
                    f"Some sign of fading: first half {pp(d.first_half_edge)}, "
                    f"second half {pp(d.second_half_edge)}"
                )
            if gap_below:
                reasons.append(gap_reason())
        else:
            letter = "A"
            reasons.append(f"{s.n} trades is enough for the estimate to be stable")
            reasons.append("No sign the edge is fading over time")
    elif e.z >= 1:
        letter = "C"
        reasons.append(f"{edge_line}, but {_p(e.p_greater)}: luck does this often")
    else:
        letter = "D"
        reasons.append(
            f"{edge_line} (z = {e.z:+.2f}); a zero-edge strategy ends up at least this "
            f"far from the market's expectation {_luck_share(e.z):.0%} of the time"
        )

    # Supporting reasons, most important first, capped at three total.
    if letter in ("C", "D", "F") and decayed and not any("decayed" in r for r in reasons):
        reasons.append(decay_reason())
    if gap_below and not any("backtest" in r for r in reasons):
        reasons.append(gap_reason())
    if s.level == "insufficient" and not any("too few" in r for r in reasons):
        reasons.append(f"Only {s.n} settled trades: far too few to trust any result")
    if letter in ("C", "D") and s.more_trades_needed:
        reasons.append(
            f"If the observed edge were real, it would take about {s.trades_needed} trades "
            f"({s.more_trades_needed} more) to confirm it"
        )
    elif letter == "D" and a.drawdown.giveback_pct is not None and a.drawdown.giveback_pct > 0.5:
        reasons.append(
            f"Gave back {a.drawdown.giveback_pct:.0%} of its peak profit, a typical "
            f"pattern when an early lucky streak fades"
        )
    if overall_note is not None:
        reasons.append(overall_note)
    verdict = VERDICT_F_DECAY if letter == "F" and not sig_neg else VERDICTS[letter]
    return Grade(letter=letter, verdict=verdict, reasons=reasons[:3])


def _luck_share(z: float) -> float:
    """Share of zero-edge strategies whose |z| is at least this large."""
    return float(2 * norm.sf(abs(z)))
