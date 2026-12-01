"""Phase 2 acceptance tests.

Several spec checks are statements about *distributions* (a no-edge strategy is graded D,
a +5pp strategy is graded A). Any single random log can be unlucky, so those checks sweep
many seeds and assert on the typical (modal) outcome rather than cherry-picking a seed.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import pytest
from scipy.stats import kstest, norm

from edge_check.grade import grade
from edge_check.metrics import Analysis, Config, analyze, edge_vs_market, to_arrays
from edge_check.synthetic import bernoulli_log, make_trades

FAST = Config(n_boot=200, n_changepoint=300, n_mc=2_000)

# ---------------------------------------------------------------------------------------
# Hand-computed 5-trade fixture (stake 100, fee 1 each)
#   price  won   pnl                     excess
#   0.50   W     100/0.5  - 100 - 1 =  99   +0.50
#   0.40   L               -100 - 1 = -101  -0.40
#   0.25   W     100/0.25 - 100 - 1 = 299   +0.75
#   0.80   W     100/0.8  - 100 - 1 =  24   +0.20
#   0.50   L               -100 - 1 = -101  -0.50
FIX_P = [0.5, 0.4, 0.25, 0.8, 0.5]
FIX_W = [True, False, True, True, False]


@pytest.fixture(scope="module")
def fixture_analysis() -> Analysis:
    trades = make_trades(FIX_P, FIX_W, stake=100, fee=1)
    return analyze(trades, Config(rolling_k=3))


def test_fixture_edge(fixture_analysis: Analysis) -> None:
    e = fixture_analysis.edge
    assert e.n == 5
    assert e.expected_wins == pytest.approx(2.45)
    assert e.actual_wins == 3
    assert e.edge == pytest.approx(0.11)  # 0.55 / 5
    assert e.variance == pytest.approx(1.0875)  # .25+.24+.1875+.16+.25
    assert e.z == pytest.approx(0.55 / math.sqrt(1.0875))  # 0.52741
    assert e.p_greater_normal == pytest.approx(norm.sf(0.55 / math.sqrt(1.0875)))
    # Exact Poisson-binomial tail by enumerating all 32 outcomes.
    exact_ge = exact_le = 0.0
    for outcome in itertools.product([0, 1], repeat=5):
        pr = math.prod(p if o else 1 - p for p, o in zip(FIX_P, outcome, strict=True))
        exact_ge += pr if sum(outcome) >= 3 else 0
        exact_le += pr if sum(outcome) <= 3 else 0
    assert e.method == "monte-carlo"
    assert e.p_greater_mc == pytest.approx(exact_ge, abs=0.015)
    assert e.p_less_mc == pytest.approx(exact_le, abs=0.015)


def test_fixture_returns(fixture_analysis: Analysis) -> None:
    r = fixture_analysis.returns
    assert r.total_staked == 500
    assert r.total_fees == 5
    assert r.net_pnl == pytest.approx(220)  # 99 - 101 + 299 + 24 - 101
    assert r.roi == pytest.approx(0.44)
    assert r.expected_roi_no_edge == pytest.approx(-0.01)  # -fees / staked
    assert r.roi_ci_low <= r.roi <= r.roi_ci_high
    assert r.roi_ci_low >= -1.01 - 1e-9 and r.roi_ci_high <= 2.99 + 1e-9


def test_fixture_drawdown(fixture_analysis: Analysis) -> None:
    d = fixture_analysis.drawdown
    assert d.equity == pytest.approx([99, -2, 297, 321, 220])
    assert d.max_drawdown == pytest.approx(101)
    assert d.max_drawdown_pct == pytest.approx(101 / 99)  # peak 99 -> -2
    assert d.peak == pytest.approx(321) and d.peak_index == 3
    assert d.giveback == pytest.approx(101)
    assert d.giveback_pct == pytest.approx(101 / 321)


def test_fixture_rolling_sample_decay_grade(fixture_analysis: Analysis) -> None:
    a = fixture_analysis
    assert a.rolling_edge == pytest.approx([0.85 / 3, 0.55 / 3, 0.45 / 3])
    assert a.cum_expected_wins == pytest.approx([0.5, 0.9, 1.15, 1.95, 2.45])
    assert a.cum_actual_wins == [1, 1, 2, 3, 3]
    assert a.decay is None  # too few trades to split
    assert a.gap is None
    s = a.sample
    sigma = math.sqrt(1.0875 / 5)
    assert s.level == "insufficient"
    assert s.avg_price == pytest.approx(0.49)
    assert s.min_detectable_edge == pytest.approx(norm.ppf(0.95) * sigma / math.sqrt(5))
    needed = math.ceil(((norm.ppf(0.95) + norm.ppf(0.8)) * sigma / 0.11) ** 2)
    assert s.trades_needed == needed == 112
    assert s.more_trades_needed == needed - 5
    g = grade(a)
    assert g.letter == "D"
    assert any("too few" in r for r in g.reasons)
    assert 2 <= len(g.reasons) <= 3


def test_unsettled_excluded() -> None:
    trades = make_trades(FIX_P, FIX_W)
    unsettled = trades[0].model_copy(update={"trade_id": "u", "won": None})
    a = analyze([*trades, unsettled], FAST)
    assert a.n_total == 6 and a.n_unsettled == 1 and a.edge.n == 5


def test_reproducible() -> None:
    log = bernoulli_log(150, edge=0.02, seed=3)
    assert analyze(log) == analyze(log)


# ---------------------------------------------------------------------------------------
# Synthetic acceptance
def test_no_edge_10k() -> None:
    a = analyze(bernoulli_log(10_000, seed=0), FAST)
    assert abs(a.edge.edge) < 0.02  # edge ~ 0 (within 2pp at n = 10k)
    # p-value roughly uniform across seeds (edge test only; cheap)
    ps: list[float] = []
    for s in range(200):
        arr = to_arrays(bernoulli_log(10_000, seed=s))
        ps.append(edge_vs_market(arr.p, arr.won, Config(), None).p_greater)
    assert kstest(ps, "uniform").pvalue > 0.01
    assert float(np.mean(ps)) == pytest.approx(0.5, abs=0.06)


def test_no_edge_grade_is_typically_d() -> None:
    grades = Counter(grade(analyze(bernoulli_log(2_000, seed=s), FAST)).letter for s in range(60))
    assert grades.most_common(1)[0][0] == "D"
    assert grades["D"] / 60 > 0.6
    assert (grades["A"] + grades["B"]) / 60 < 0.12  # false "edge" verdicts stay rare


def test_true_edge_5pp_n500_is_typically_a() -> None:
    grades = Counter(
        grade(analyze(bernoulli_log(500, edge=0.05, seed=s), FAST)).letter for s in range(60)
    )
    assert grades.most_common(1)[0][0] == "A"
    assert grades["A"] / 60 > 0.45
    # F only via a (rare) decay false alarm whose second half happens to be negative
    assert grades["F"] / 60 <= 0.05


def test_true_edge_exact_realisation_is_a() -> None:
    """Deterministic version: wins land exactly at price + 5pp, spread evenly in time."""
    rng = np.random.default_rng(1)
    p = np.round(rng.uniform(0.3, 0.6, 500), 4)
    acc = np.cumsum(p + 0.05)
    won = np.diff(np.floor(np.concatenate([[0.0], acc]))) > 0
    a = analyze(make_trades(p, won))
    assert a.edge.edge == pytest.approx(0.05, abs=0.003)
    assert grade(a).letter == "A"


DECAY = [0.20] * 40 + [-0.03] * 120


def test_lucky_start_then_decay() -> None:
    runs = [analyze(bernoulli_log(160, edge=DECAY, seed=s), FAST) for s in range(80)]
    flagged = [r for r in runs if r.decay is not None and r.decay.decayed]
    assert len(flagged) / len(runs) > 0.5  # decay flag is on in the typical run
    letters = Counter(grade(r).letter for r in runs)
    assert (letters["D"] + letters["F"]) / len(runs) > 0.5
    assert letters["A"] / len(runs) <= 0.05  # a strong lucky streak can still fool it rarely
    # ...and whenever the flag fires, the grade is never A/B
    assert all(grade(r).letter in "CDF" for r in flagged)


def test_decay_flag_false_alarm_rate() -> None:
    runs = [analyze(bernoulli_log(300, edge=0.03, seed=s), FAST) for s in range(100)]
    rate = sum(r.decay is not None and r.decay.decayed for r in runs) / len(runs)
    assert rate < 0.15  # documented ~7% under a constant edge


def test_changepoint_locates_break() -> None:
    p = np.full(160, 0.4)
    i40, i120 = np.arange(40), np.arange(120)
    won = np.r_[(i40 * 3) % 5 < 3, (i120 * 11) % 30 < 11]  # 60% then 36.7%, evenly spread
    a = analyze(make_trades(p, won))
    assert a.decay is not None
    assert a.decay.changepoint_index is not None
    assert 30 <= a.decay.changepoint_index <= 50
    assert a.decay.decayed and a.decay.trend_p < 0.05


# ---------------------------------------------------------------------------------------
# Backtest vs live
def test_backtest_live_gap() -> None:
    bt = bernoulli_log(300, edge=0.08, seed=1)
    live = bernoulli_log(200, edge=-0.04, seed=2)
    trades = [t.model_copy(update={"segment": "backtest"}) for t in bt] + [
        t.model_copy(
            update={"trade_id": "L" + t.trade_id, "placed_at": t.placed_at.replace(year=2027)}
        )
        for t in live
    ]
    a = analyze(trades, FAST)
    assert a.gap is not None
    assert a.gap.backtest.edge.n == 300 and a.gap.live.edge.n == 200
    assert a.gap.live_below_backtest_ci
    g = grade(a)
    assert g.letter in ("B", "C", "D", "F")
    assert any("backtest" in r for r in g.reasons)
