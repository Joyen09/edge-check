"""Render an Analysis + Grade as Markdown and self-contained (offline) HTML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from edge_check import __version__
from edge_check.grade import Grade, pp
from edge_check.metrics import Analysis


def _env() -> Environment:
    return Environment(
        loader=PackageLoader("edge_check", "templates"),
        autoescape=select_autoescape(["html.j2"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def _pval(x: float) -> str:
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def _money(x: float) -> str:
    return f"{x:+,.2f}" if x else "0.00"


def _pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


@dataclass(frozen=True)
class Row:
    label: str
    value: str
    explain: str


@dataclass(frozen=True)
class Options:
    title: str = "edge-check report"
    # How the two segments are named (the Kalshi demo uses in-sample / out-of-sample).
    segment_names: tuple[str, str] = ("Backtest", "Live")
    gap_explain: str = (
        "Backtests usually flatter a strategy (hindsight, perfect fills). Live results below "
        "the backtest's range suggest the backtest was overfit or unrealistic."
    )
    extra_sections: tuple[dict[str, Any], ...] = ()


def context(a: Analysis, g: Grade, opts: Options | None = None) -> dict[str, Any]:
    opts = opts or Options()
    seg_a, seg_b = opts.segment_names
    e, r, d, dec, s, gap = a.edge, a.returns, a.drawdown, a.decay, a.sample, a.gap
    luck_p = e.p_greater if e.edge >= 0 else e.p_less
    p_method = (
        "Monte-Carlo simulation of 10,000 no-edge histories"
        if e.method == "monte-carlo"
        else "normal approximation"
    )
    decay_word = (
        "n/a (too few trades)"
        if dec is None
        else "YES"
        if dec.decayed
        else "minor"
        if dec.minor_decay
        else "no"
    )

    summary = [
        Row("Grade", g.letter, g.verdict),
        Row("Edge vs market", pp(e.edge), f"p-value {_pval(luck_p)}"),
        Row("Settled trades", f"{e.n}", f"{a.n_unsettled} unsettled excluded"),
        Row(
            "Max drawdown",
            _money(-d.max_drawdown),
            f"{_pct(d.max_drawdown_pct)} of the profit peak at the time"
            if d.max_drawdown_pct is not None
            else "never in profit",
        ),
        Row("Edge decayed?", decay_word, ""),
    ]

    sections: list[dict[str, Any]] = []

    # --- Edge
    sections.append(
        {
            "title": "Edge: did it beat the market's own odds?",
            "rows": [
                Row(
                    "Win rate",
                    f"{e.actual_wins}/{e.n} = {e.actual_wins / e.n:.1%}",
                    "Share of settled bets that won.",
                ),
                Row(
                    "Market-implied win rate",
                    f"{e.expected_wins / e.n:.1%} ({e.expected_wins:.1f} wins)",
                    "Each price is the market's estimate of the chance to win. Adding them up "
                    "gives the wins a strategy with no skill at all would expect.",
                ),
                Row(
                    "Edge",
                    pp(e.edge),
                    "Actual minus expected wins, per trade, in percentage points. This, not "
                    "the win rate, is what tells you whether the strategy knows something the "
                    "market didn't. A 40% win rate on bets priced at 35% is good; a 55% win "
                    "rate on bets priced at 60% is bad.",
                ),
                Row(
                    "z-score",
                    f"{e.z:+.2f}",
                    "How many standard deviations the result is from zero edge. Within "
                    "±1 is everyday luck.",
                ),
                Row(
                    "p-value (luck)",
                    _pval(luck_p),
                    f"The chance a zero-edge strategy taking these exact bets would do "
                    f"{'at least this well' if e.edge >= 0 else 'this badly or worse'} by luck "
                    f"({p_method}). Below 0.05 is conventionally called significant.",
                ),
            ],
        }
    )

    # --- Returns
    sections.append(
        {
            "title": "Returns",
            "rows": [
                Row(
                    "Net P&L",
                    _money(r.net_pnl),
                    f"Profit after {r.total_fees:,.2f} in fees on {r.total_staked:,.2f} staked.",
                ),
                Row(
                    "ROI",
                    _pct(r.roi, signed=True),
                    "Net profit per unit staked.",
                ),
                Row(
                    "ROI 95% range",
                    f"{_pct(r.roi_ci_low, True)} to {_pct(r.roi_ci_high, True)}",
                    "Re-shuffling the same trades 10,000 times (bootstrap) shows how much the "
                    "ROI could swing on luck alone. A range that straddles the no-edge ROI "
                    "below means the return is not distinguishable from luck.",
                ),
                Row(
                    "No-edge ROI",
                    _pct(r.expected_roi_no_edge, signed=True),
                    "What a strategy with zero edge expects to earn on these bets: buying at "
                    "a fair price breaks even before costs, so fees make it negative.",
                ),
            ],
        }
    )

    # --- Drawdown
    sections.append(
        {
            "title": "Drawdown",
            "rows": [
                Row(
                    "Max drawdown",
                    _money(-d.max_drawdown),
                    "Largest fall in cumulative profit from a previous high.",
                ),
                Row(
                    "Max drawdown (% of peak)",
                    _pct(d.max_drawdown_pct),
                    "The same fall as a share of the profit high at the time. Over 100% "
                    "means it fell from a profit into a loss.",
                ),
                Row(
                    "Peak profit / now",
                    f"{_money(d.peak)} / {_money(d.final)}",
                    f"Gave back {_pct(d.giveback_pct)} of its best result."
                    if d.giveback_pct is not None
                    else "It was never in profit.",
                ),
            ],
        }
    )

    # --- Decay
    if dec is not None:
        cp = (
            f"Sharpest break after trade {dec.changepoint_index}: "
            f"{pp(dec.changepoint_edge_before or 0)} before, "
            f"{pp(dec.changepoint_edge_after or 0)} after "
            f"(p {_pval(dec.changepoint_p or 1)} that a break this sharp is luck)."
            if dec.changepoint_index is not None
            else "Not enough trades to locate a break."
        )
        sections.append(
            {
                "title": "Is the edge fading?",
                "rows": [
                    Row(
                        "First half / second half",
                        f"{pp(dec.first_half_edge)} / {pp(dec.second_half_edge)}",
                        f"Edge in the earlier vs later half of the trades "
                        f"(p {_pval(dec.halves_p)} that the drop is luck).",
                    ),
                    Row(
                        "Trend",
                        f"{dec.trend_per_100 * 100:+.1f}pp per 100 trades",
                        f"A straight line fitted through the per-trade results "
                        f"(p {_pval(dec.trend_p)} that a decline this steep is luck).",
                    ),
                    Row(
                        "Change point (CUSUM)",
                        f"after trade {dec.changepoint_index}"
                        if dec.changepoint_index is not None
                        else "n/a",
                        cp,
                    ),
                    Row(
                        "Decay flag",
                        decay_word,
                        "Set when the second half is worse and either the halves test or "
                        "the trend test is significant at 0.05. A strategy whose early "
                        "results were luck typically shows exactly this pattern.",
                    ),
                ],
            }
        )

    # --- Sample size
    needed = (
        f"About {s.trades_needed} trades in total ({s.more_trades_needed} more) for an "
        f"80% chance of confirming an edge of {pp(e.edge)}, if it is real."
        if s.trades_needed is not None and s.more_trades_needed
        else "Already confirmed at this sample size."
        if s.trades_needed is not None
        else "No positive edge to confirm."
    )
    warn = {
        "insufficient": "Insufficient sample: under 30 trades, no conclusion is reliable.",
        "small": "Small sample: under 100 trades, treat every number here as rough.",
    }.get(s.level or "", "")
    sections.append(
        {
            "title": "Sample size",
            "warning": warn,
            "rows": [
                Row(
                    "Minimum detectable edge",
                    pp(s.min_detectable_edge),
                    f"With {s.n} trades at an average price of {s.avg_price:.2f}, an edge "
                    f"smaller than this cannot be told apart from luck.",
                ),
                Row(
                    "Trades needed",
                    f"{s.trades_needed:,}" if s.trades_needed is not None else "n/a",
                    needed,
                ),
            ],
        }
    )

    # --- Backtest vs live
    if gap is not None:
        sections.append(
            {
                "title": f"{seg_a} vs {seg_b.lower()}",
                "rows": [
                    Row(
                        seg_a,
                        f"{pp(gap.backtest.edge.edge)} edge, ROI {_pct(gap.backtest.roi, True)}",
                        f"{gap.backtest.edge.n} trades; 95% range of edge "
                        f"{pp(gap.backtest_ci_low)} to {pp(gap.backtest_ci_high)}.",
                    ),
                    Row(
                        seg_b,
                        f"{pp(gap.live.edge.edge)} edge, ROI {_pct(gap.live.roi, True)}",
                        f"{gap.live.edge.n} trades.",
                    ),
                    Row(
                        f"{seg_b} below {seg_a.lower()} range?",
                        "YES" if gap.live_below_backtest_ci else "no",
                        opts.gap_explain,
                    ),
                ],
            }
        )

    sections.extend(opts.extra_sections)
    return {
        "title": opts.title,
        "version": __version__,
        "grade": g,
        "summary": summary,
        "sections": sections,
        "charts": [],
    }


def render_markdown(
    a: Analysis,
    g: Grade,
    opts: Options | None = None,
    chart_paths: dict[str, str] | None = None,
) -> str:
    from edge_check.charts import CHARTS

    ctx = context(a, g, opts)
    ctx["charts"] = [{"caption": CHARTS[k][0], "src": v} for k, v in (chart_paths or {}).items()]
    return _env().get_template("report.md.j2").render(**ctx)


def render_html(a: Analysis, g: Grade, opts: Options | None = None) -> str:
    from edge_check.charts import CHARTS, render_svgs

    ctx = context(a, g, opts)
    ctx["charts"] = [{"caption": CHARTS[k][0], "svg": svg} for k, svg in render_svgs(a).items()]
    return _env().get_template("report.html.j2").render(**ctx)


def write_reports(
    a: Analysis,
    g: Grade,
    *,
    html: Path | None = None,
    md: Path | None = None,
    opts: Options | None = None,
    md_charts: bool = True,
) -> None:
    if html is not None:
        html.write_text(render_html(a, g, opts), encoding="utf-8")
    if md is not None:
        paths: dict[str, str] = {}
        if md_charts:
            from edge_check.charts import save_pngs

            chart_dir = md.parent / f"{md.stem}_charts"
            paths = {k: f"{chart_dir.name}/{p.name}" for k, p in save_pngs(a, chart_dir).items()}
        md.write_text(render_markdown(a, g, opts, paths), encoding="utf-8")
