"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from edge_check.grade import grade, pp
from edge_check.loader import TradeFileError, load_trades_csv
from edge_check.metrics import Analysis, Config, analyze
from edge_check.report import write_reports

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
    write_reports(a, g, html=html, md=md, title=title)
    if json_out is not None:
        payload = {"grade": g.model_dump(), "analysis": a.model_dump()}
        import json

        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for path in (html, md, json_out):
        if path is not None:
            typer.echo(f"wrote {path}")


@app.command("version")
def version_cmd() -> None:
    """Print the version."""
    from edge_check import __version__

    typer.echo(__version__)
