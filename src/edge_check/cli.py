"""Command-line interface."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

from edge_check.grade import grade, pp
from edge_check.loader import TradeFileError, load_trades_csv
from edge_check.metrics import Analysis, Config, analyze
from edge_check.report import Options, write_reports

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Does a prediction-market strategy have a real edge, or did it get lucky?",
)


def print_summary(a: Analysis, letter: str, verdict: str, reasons: list[str]) -> None:
    e = a.edge
    p = e.p_greater if e.edge >= 0 else e.p_less
    typer.echo(f"Grade {letter}: {verdict}")
    for r in reasons:
        typer.echo(f"  - {r}")
    decayed = "n/a" if a.decay is None else ("YES" if a.decay.decayed else "no")
    typer.echo(
        f"Edge {pp(e.edge)} (p={p:.3f}, n={e.n}) | ROI {a.returns.roi:+.1%} | "
        f"max drawdown {a.drawdown.max_drawdown:,.2f} | decay: {decayed}"
    )


@app.command("analyze")
def analyze_cmd(
    trades_csv: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    html: Annotated[Path | None, typer.Option(help="Write an HTML report here.")] = None,
    md: Annotated[Path | None, typer.Option(help="Write a Markdown report here.")] = None,
    title: Annotated[str, typer.Option(help="Report title.")] = "edge-check report",
    rolling_k: Annotated[int, typer.Option(help="Window for the rolling edge.")] = 30,
    seed: Annotated[int, typer.Option(help="Seed for Monte-Carlo / bootstrap.")] = Config.seed,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Write all metrics as JSON here.")
    ] = None,
) -> None:
    """Grade a strategy from its trade log (CSV; see examples/template.csv)."""
    try:
        trades = load_trades_csv(trades_csv)
    except TradeFileError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    try:
        a = analyze(trades, Config(rolling_k=rolling_k, seed=seed))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    g = grade(a)
    print_summary(a, g.letter, g.verdict, g.reasons)
    write_reports(a, g, html=html, md=md, opts=Options(title=title))
    if json_out is not None:
        payload = {"grade": g.model_dump(), "analysis": a.model_dump()}
        import json

        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for path in (html, md, json_out):
        if path is not None:
            typer.echo(f"wrote {path}")


@app.command("kalshi-demo")
def kalshi_demo_cmd(
    series: Annotated[str, typer.Option(help="Kalshi series ticker, e.g. KXNBAGAME.")],
    from_: Annotated[
        datetime, typer.Option("--from", formats=["%Y-%m-%d"], help="First close date (UTC).")
    ],
    to: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"], help="Last close date (UTC).")],
    hours_before: Annotated[
        float, typer.Option(help="Decide N hours before scheduled close.")
    ] = 6.0,
    price_low: Annotated[float, typer.Option(help="Lowest underdog ask to buy.")] = 0.30,
    price_high: Annotated[float, typer.Option(help="Highest underdog ask to buy.")] = 0.45,
    stake: Annotated[float, typer.Option(help="Intended stake per trade ($).")] = 100.0,
    participation: Annotated[
        float, typer.Option(help="Max share of the previous hour's volume we can fill.")
    ] = 0.10,
    fee_coefficient: Annotated[
        float | None,
        typer.Option(
            help="Coefficient of Kalshi's General Trading Fees Table. Not defaulted: read the "
            "current kalshi.com/docs/kalshi-fee-schedule.pdf and pass it explicitly."
        ),
    ] = None,
    oos_split: Annotated[float, typer.Option(help="In-sample share of trades (by time).")] = 0.7,
    cache_dir: Annotated[Path, typer.Option(help="Where raw API responses are cached.")] = Path(
        "data"
    ),
    offline: Annotated[bool, typer.Option(help="Use only cached responses.")] = False,
    html: Annotated[Path | None, typer.Option(help="Write an HTML report here.")] = None,
    md: Annotated[Path | None, typer.Option(help="Write a Markdown report here.")] = None,
    trades_csv: Annotated[
        Path | None, typer.Option("--csv", help="Write the generated trade log here.")
    ] = None,
) -> None:
    """Backtest a deliberately naive underdog strategy on Kalshi public data, then grade it."""
    from decimal import Decimal

    from edge_check.kalshi.client import CacheMiss, KalshiClient
    from edge_check.kalshi.demo import hygiene_section, run_demo
    from edge_check.kalshi.strategy import Params
    from edge_check.loader import write_trades_csv

    start = from_.replace(tzinfo=UTC)
    end = to.replace(tzinfo=UTC) + timedelta(days=1) - timedelta(seconds=1)
    params = Params(
        hours_before=hours_before,
        price_low=Decimal(str(price_low)),
        price_high=Decimal(str(price_high)),
        stake=Decimal(str(stake)),
        participation=Decimal(str(participation)),
    )
    client = KalshiClient(cache_dir, offline=offline)
    try:
        res = run_demo(
            client,
            series,
            start,
            end,
            params,
            fee_coefficient=Decimal(str(fee_coefficient)) if fee_coefficient is not None else None,
            oos_fraction=oos_split,
        )
    except CacheMiss as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    finally:
        client.close()
    h = res.hygiene
    typer.echo(
        f"{h.events_seen} games, {h.signals} signals, {len(res.trades)} filled trades "
        f"({client.requests_made} API requests, {client.cache_hits} from cache)"
    )
    if trades_csv is not None:
        write_trades_csv(res.trades, trades_csv)
    if not res.trades:
        typer.echo("no trades: nothing to grade", err=True)
        raise typer.Exit(1)
    a = analyze(res.trades)
    g = grade(a)
    print_summary(a, g.letter, g.verdict, g.reasons)
    if not h.fees_applied:
        typer.echo("warning: fees not applied (no --fee-coefficient given)", err=True)
    opts = Options(
        title=f"edge-check: naive underdog strategy on {series}, {from_:%Y-%m-%d} to {to:%Y-%m-%d}",
        segment_names=("In-sample", "Out-of-sample"),
        gap_explain="If the out-of-sample edge falls below the in-sample range, whatever "
        "worked early did not carry forward.",
        extra_sections=(hygiene_section(res),),
    )
    write_reports(a, g, html=html, md=md, opts=opts)
    for path in (html, md, trades_csv):
        if path is not None:
            typer.echo(f"wrote {path}")


@app.command("version")
def version_cmd() -> None:
    """Print the version."""
    from edge_check import __version__

    typer.echo(__version__)
