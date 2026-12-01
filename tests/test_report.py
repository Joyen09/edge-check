from __future__ import annotations

import os
import re
from pathlib import Path

from typer.testing import CliRunner

from edge_check.cli import app
from edge_check.grade import grade
from edge_check.metrics import Config, analyze
from edge_check.report import Options, render_html, render_markdown, write_reports
from edge_check.synthetic import make_trades

GOLDEN = Path(__file__).parent / "golden" / "fixture_report.md"
FIX_P = [0.5, 0.4, 0.25, 0.8, 0.5]
FIX_W = [True, False, True, True, False]


def _fixture_md() -> str:
    a = analyze(make_trades(FIX_P, FIX_W, stake=100, fee=1), Config(rolling_k=3))
    return render_markdown(a, grade(a), Options(title="Fixture report"))


def test_markdown_golden() -> None:
    md = _fixture_md()
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(md, encoding="utf-8")
    assert md == GOLDEN.read_text(encoding="utf-8")


def test_html_is_self_contained() -> None:
    a = analyze(make_trades(FIX_P * 10, FIX_W * 10), Config(n_boot=200))
    html = render_html(a, grade(a))
    assert html.count("<svg") == 3
    # Nothing is fetched at render time: no external scripts, styles, images or fonts.
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', html)
    assert "@import" not in html and "<script" not in html


def test_write_reports(tmp_path: Path) -> None:
    a = analyze(make_trades(FIX_P * 10, FIX_W * 10), Config(n_boot=200))
    md, html = tmp_path / "r.md", tmp_path / "r.html"
    write_reports(a, grade(a), html=html, md=md)
    assert html.read_text().startswith("<!doctype html>")
    for name in ("equity", "rolling", "wins"):
        assert (tmp_path / "r_charts" / f"{name}.png").stat().st_size > 1000
        assert f"r_charts/{name}.png" in md.read_text()


def test_cli_analyze(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "r.md"
    res = CliRunner().invoke(
        app, ["analyze", str(root / "examples" / "template.csv"), "--md", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert res.output.startswith("Grade ")
    assert out.exists()


def test_cli_reports_bad_csv(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("trade_id,placed_at,market,side,stake,price,won\nx,2026-01-01,M,S,10,2,true\n")
    res = CliRunner().invoke(app, ["analyze", str(bad)])
    assert res.exit_code == 2
    assert "line 2, column 'price'" in res.output
