"""Core statistics: is the hit rate above what the market already priced in?

Conventions
-----------
* ``p_i`` is the entry price, i.e. the market-implied win probability at the time of the bet.
* Per-trade *excess* is ``won_i - p_i``. Under the "no edge" null each trade wins with
  probability ``p_i`` so the excess has mean 0 and variance ``p_i (1 - p_i)``.
* Edges are stored as fractions (0.05 == +5 percentage points); the report converts to pp.
* Trades are ordered by ``placed_at`` (then ``trade_id``) for every time-based metric.
* Every random procedure draws from its own child of ``np.random.SeedSequence(seed)`` so the
  output is reproducible and independent of the order the metrics are computed in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import norm

from edge_check.models import Segment, Trade

FloatArr = NDArray[np.float64]


@dataclass(frozen=True)
class Config:
    alpha: float = 0.05
    rolling_k: int = 30
    n_mc: int = 10_000  # Monte-Carlo sims for the exact-ish edge p-value
    mc_max_n: int = 200  # use the Monte-Carlo p-value when n is below this
    n_boot: int = 10_000  # bootstrap resamples for the ROI CI
    n_changepoint: int = 2_000  # null sims for the CUSUM change-point test
    min_segment: int = 10  # smallest segment either side of a change point
    minor_decay_alpha: float = 0.10
    power: float = 0.80  # for "how many trades to confirm" estimates
    seed: int = 20261201
    insufficient_n: int = 30
    small_n: int = 100


class _M(BaseModel):
    model_config = ConfigDict(frozen=True)


class EdgeResult(_M):
    n: int
    expected_wins: float
    actual_wins: int
    edge: float  # (actual - expected) / n
    variance: float  # sum p(1-p)
    z: float
    p_greater_normal: float
    p_less_normal: float
    p_greater_mc: float | None
    p_less_mc: float | None
    method: str  # which p-value drives the verdict

    @property
    def p_greater(self) -> float:
        return self.p_greater_mc if self.p_greater_mc is not None else self.p_greater_normal

    @property
    def p_less(self) -> float:
        return self.p_less_mc if self.p_less_mc is not None else self.p_less_normal


class ReturnResult(_M):
    total_staked: float
    total_fees: float
    net_pnl: float
    roi: float
    roi_ci_low: float
    roi_ci_high: float
    expected_roi_no_edge: float  # = -fees / staked (fair prices have zero expectation)


class DrawdownResult(_M):
    equity: list[float]  # cumulative P&L after each trade
    max_drawdown: float  # largest peak-to-trough fall in P&L units
    max_drawdown_pct: float | None  # largest fall as a share of the peak profit at the time
    peak: float
    peak_index: int | None  # 0-based trade index of the profit peak (None if never > 0)
    final: float
    giveback: float  # peak - final
    giveback_pct: float | None


class DecayResult(_M):
    first_half_edge: float
    second_half_edge: float
    halves_z: float
    halves_p: float
    trend_per_100: float  # fitted change in edge per 100 trades (negative = getting worse)
    trend_z: float  # positive = getting worse
    trend_p: float
    changepoint_index: int | None  # trade index where the CUSUM split is sharpest
    changepoint_edge_before: float | None
    changepoint_edge_after: float | None
    changepoint_z: float | None
    changepoint_p: float | None
    decayed: bool
    minor_decay: bool


class SampleSizeResult(_M):
    n: int
    level: str | None  # "insufficient" | "small" | None
    avg_price: float
    min_detectable_edge: float  # edge that would just reach significance at this n
    trades_needed: int | None  # total n to confirm the observed edge with `power`
    more_trades_needed: int | None


class SegmentResult(_M):
    segment: Segment
    edge: EdgeResult
    roi: float


class GapResult(_M):
    backtest: SegmentResult
    live: SegmentResult
    backtest_ci_low: float
    backtest_ci_high: float
    live_below_backtest_ci: bool


class Analysis(_M):
    n_total: int
    n_unsettled: int
    edge: EdgeResult
    returns: ReturnResult
    drawdown: DrawdownResult
    rolling_edge: list[float]  # mean excess over trailing window, from trade k-1 onwards
    rolling_k: int
    cum_expected_wins: list[float]
    cum_actual_wins: list[int]
    decay: DecayResult | None
    sample: SampleSizeResult
    gap: GapResult | None
    alpha: float


# --------------------------------------------------------------------------------------
@dataclass
class Arrays:
    p: FloatArr
    won: FloatArr
    stake: FloatArr
    fee: FloatArr
    pnl: FloatArr
    segment: list[Segment] = field(default_factory=lambda: [])

    @property
    def n(self) -> int:
        return int(self.p.size)

    def subset(self, mask: NDArray[np.bool_]) -> Arrays:
        return Arrays(
            self.p[mask],
            self.won[mask],
            self.stake[mask],
            self.fee[mask],
            self.pnl[mask],
            [s for s, m in zip(self.segment, mask, strict=True) if m],
        )


def to_arrays(trades: Sequence[Trade]) -> Arrays:
    settled = sorted((t for t in trades if t.settled), key=lambda t: (t.placed_at, t.trade_id))
    return Arrays(
        p=np.array([float(t.price) for t in settled], dtype=np.float64),
        won=np.array([1.0 if t.won else 0.0 for t in settled], dtype=np.float64),
        stake=np.array([float(t.stake) for t in settled], dtype=np.float64),
        fee=np.array([float(t.fee) for t in settled], dtype=np.float64),
        pnl=np.array([float(t.pnl or 0) for t in settled], dtype=np.float64),
        segment=[t.segment for t in settled],
    )


def _rngs(seed: int) -> dict[str, np.random.Generator]:
    names = ["mc", "boot", "changepoint"]
    kids = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(k) for n, k in zip(names, kids, strict=True)}


# --------------------------------------------------------------------------------------
def edge_vs_market(
    p: FloatArr, won: FloatArr, cfg: Config, rng: np.random.Generator | None
) -> EdgeResult:
    n = int(p.size)
    expected = float(p.sum())
    actual = round(float(won.sum()))
    var = float((p * (1 - p)).sum())
    z = (actual - expected) / math.sqrt(var) if var > 0 else 0.0
    p_gt_mc: float | None = None
    p_lt_mc: float | None = None
    if rng is not None and 0 < n < cfg.mc_max_n:
        sims = np.empty(cfg.n_mc, dtype=np.int64)
        chunk = max(1, 2_000_000 // n)
        for s in range(0, cfg.n_mc, chunk):
            m = min(chunk, cfg.n_mc - s)
            sims[s : s + m] = (rng.random((m, n)) < p).sum(axis=1)
        # (k + 1) / (N + 1): never reports an impossible p of exactly 0.
        p_gt_mc = (int((sims >= actual).sum()) + 1) / (cfg.n_mc + 1)
        p_lt_mc = (int((sims <= actual).sum()) + 1) / (cfg.n_mc + 1)
    return EdgeResult(
        n=n,
        expected_wins=expected,
        actual_wins=actual,
        edge=(actual - expected) / n if n else 0.0,
        variance=var,
        z=z,
        p_greater_normal=float(norm.sf(z)),
        p_less_normal=float(norm.cdf(z)),
        p_greater_mc=p_gt_mc,
        p_less_mc=p_lt_mc,
        method="monte-carlo" if p_gt_mc is not None else "normal",
    )


def returns(a: Arrays, cfg: Config, rng: np.random.Generator) -> ReturnResult:
    staked = float(a.stake.sum())
    fees = float(a.fee.sum())
    pnl = float(a.pnl.sum())
    roi = pnl / staked
    n = a.n
    rois = np.empty(cfg.n_boot)
    chunk = max(1, 2_000_000 // n)
    for s in range(0, cfg.n_boot, chunk):
        m = min(chunk, cfg.n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        rois[s : s + m] = a.pnl[idx].sum(axis=1) / a.stake[idx].sum(axis=1)
    lo, hi = np.quantile(rois, [0.025, 0.975])
    return ReturnResult(
        total_staked=staked,
        total_fees=fees,
        net_pnl=pnl,
        roi=roi,
        roi_ci_low=float(lo),
        roi_ci_high=float(hi),
        expected_roi_no_edge=-fees / staked,
    )


def drawdown(pnl: FloatArr) -> DrawdownResult:
    eq = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.maximum(eq, 0.0))  # the starting balance (0) is a peak
    dd = peak - eq
    pos = peak > 0
    max_pct = float((dd[pos] / peak[pos]).max()) if pos.any() else None
    final_peak = float(peak[-1])
    final = float(eq[-1])
    peak_index = int(np.argmax(eq)) if final_peak > 0 else None
    give = final_peak - final
    return DrawdownResult(
        equity=[float(x) for x in eq],
        max_drawdown=float(dd.max()),
        max_drawdown_pct=max_pct,
        peak=final_peak,
        peak_index=peak_index,
        final=final,
        giveback=give,
        giveback_pct=give / final_peak if final_peak > 0 else None,
    )


def rolling_edge(excess: FloatArr, k: int) -> list[float]:
    if excess.size < k:
        return []
    c = np.concatenate([[0.0], np.cumsum(excess)])
    return [float(x) for x in (c[k:] - c[:-k]) / k]


def _split_stats(x: FloatArr, v: FloatArr, m: int) -> tuple[FloatArr, FloatArr, FloatArr]:
    """For each split t (first t trades vs the rest) of each row: z of (before - after)."""
    n = x.shape[-1]
    s = np.cumsum(x, axis=-1)
    vv = np.cumsum(v)
    t = np.arange(1, n + 1, dtype=np.float64)
    rest = np.maximum(n - t, 1.0)
    before = s / t
    after = (s[..., -1:] - s) / rest
    se = np.sqrt(vv / t**2 + (vv[-1] - vv) / rest**2)
    z = (before - after) / se
    sl = slice(m - 1, n - m)
    return z[..., sl], before[..., sl], after[..., sl]


def decay(p: FloatArr, won: FloatArr, cfg: Config, rng: np.random.Generator) -> DecayResult | None:
    n = int(p.size)
    if n < 2 * cfg.min_segment:
        return None
    x = won - p
    v = p * (1 - p)
    h = n // 2
    e1, e2 = float(x[:h].mean()), float(x[h:].mean())
    se_h = math.sqrt(float(v[:h].sum()) / h**2 + float(v[h:].sum()) / (n - h) ** 2)
    z_h = (e1 - e2) / se_h
    p_h = float(norm.sf(z_h))

    # Weighted least-squares trend of excess on trade index (weights 1/var).
    t = np.arange(n, dtype=np.float64)
    w = 1 / v
    tbar = float((w * t).sum() / w.sum())
    sxx = float((w * (t - tbar) ** 2).sum())
    slope = float((w * (t - tbar) * x).sum()) / sxx
    z_t = -slope * math.sqrt(sxx)
    p_t = float(norm.sf(z_t))

    # CUSUM change point: the split where the standardized drop is largest. Its p-value
    # comes from simulating the same max-statistic when the edge is constant all along.
    m = cfg.min_segment
    cp_idx = cp_before = cp_after = cp_z = cp_p = None
    if n >= 2 * m + 1:
        z, before, after = _split_stats(x, v, m)
        j = int(np.argmax(z))
        cp_z = float(z[j])
        cp_idx = j + m  # first trade index *after* the split
        cp_before, cp_after = float(before[j]), float(after[j])
        q = np.clip(p + float(x.mean()), 1e-9, 1 - 1e-9)
        exceed = 0
        chunk = max(1, 2_000_000 // n)
        for s in range(0, cfg.n_changepoint, chunk):
            k = min(chunk, cfg.n_changepoint - s)
            sim = (rng.random((k, n)) < q).astype(np.float64) - p
            zs, _, _ = _split_stats(sim, v, m)
            exceed += int((zs.max(axis=1) >= cp_z).sum())
        cp_p = (exceed + 1) / (cfg.n_changepoint + 1)

    worse = e2 < e1
    decayed = worse and (p_h < cfg.alpha or p_t < cfg.alpha)
    candidates = [p_h, p_t] + ([cp_p] if cp_p is not None else [])
    minor = worse and not decayed and min(candidates) < cfg.minor_decay_alpha
    return DecayResult(
        first_half_edge=e1,
        second_half_edge=e2,
        halves_z=z_h,
        halves_p=p_h,
        trend_per_100=slope * 100,
        trend_z=z_t,
        trend_p=p_t,
        changepoint_index=cp_idx,
        changepoint_edge_before=cp_before,
        changepoint_edge_after=cp_after,
        changepoint_z=cp_z,
        changepoint_p=cp_p,
        decayed=decayed,
        minor_decay=minor,
    )


def sample_size(p: FloatArr, edge: float, cfg: Config, significant: bool) -> SampleSizeResult:
    n = int(p.size)
    sigma = math.sqrt(float((p * (1 - p)).mean()))
    z_a = float(norm.ppf(1 - cfg.alpha))
    z_b = float(norm.ppf(cfg.power))
    mde = z_a * sigma / math.sqrt(n)
    needed: int | None = None
    more: int | None = None
    if edge > 0:
        needed = math.ceil(((z_a + z_b) * sigma / edge) ** 2)
        more = 0 if significant else max(0, needed - n)
    level = "insufficient" if n < cfg.insufficient_n else "small" if n < cfg.small_n else None
    return SampleSizeResult(
        n=n,
        level=level,
        avg_price=float(p.mean()),
        min_detectable_edge=mde,
        trades_needed=needed,
        more_trades_needed=more,
    )


def _segment(a: Arrays, seg: Segment, cfg: Config) -> SegmentResult:
    return SegmentResult(
        segment=seg,
        edge=edge_vs_market(a.p, a.won, cfg, rng=None),
        roi=float(a.pnl.sum() / a.stake.sum()),
    )


def gap(a: Arrays, cfg: Config) -> GapResult | None:
    is_bt = np.array([s == "backtest" for s in a.segment], dtype=np.bool_)
    if not is_bt.any() or is_bt.all():
        return None
    bt = _segment(a.subset(is_bt), "backtest", cfg)
    live = _segment(a.subset(~is_bt), "live", cfg)
    half = float(norm.ppf(0.975)) * math.sqrt(bt.edge.variance) / bt.edge.n
    lo, hi = bt.edge.edge - half, bt.edge.edge + half
    return GapResult(
        backtest=bt,
        live=live,
        backtest_ci_low=lo,
        backtest_ci_high=hi,
        live_below_backtest_ci=live.edge.edge < lo,
    )


def analyze(trades: Sequence[Trade], cfg: Config | None = None) -> Analysis:
    cfg = cfg or Config()
    a = to_arrays(trades)
    if a.n == 0:
        raise ValueError("no settled trades to analyse")
    rngs = _rngs(cfg.seed)
    e = edge_vs_market(a.p, a.won, cfg, rngs["mc"])
    excess = a.won - a.p
    return Analysis(
        n_total=len(trades),
        n_unsettled=len(trades) - a.n,
        edge=e,
        returns=returns(a, cfg, rngs["boot"]),
        drawdown=drawdown(a.pnl),
        rolling_edge=rolling_edge(excess, cfg.rolling_k),
        rolling_k=cfg.rolling_k,
        cum_expected_wins=[float(x) for x in np.cumsum(a.p)],
        cum_actual_wins=[int(x) for x in np.cumsum(a.won)],
        decay=decay(a.p, a.won, cfg, rngs["changepoint"]),
        sample=sample_size(a.p, e.edge, cfg, significant=e.p_greater < cfg.alpha),
        gap=gap(a, cfg),
        alpha=cfg.alpha,
    )
