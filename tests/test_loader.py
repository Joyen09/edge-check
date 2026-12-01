from decimal import Decimal
from pathlib import Path

import pytest

from edge_check.loader import TradeFileError, load_trades_csv

ROOT = Path(__file__).resolve().parents[1]
HEADER = "trade_id,placed_at,settled_at,market,side,stake,price,decimal_odds,fee,won,segment\n"


def write(tmp_path: Path, body: str, header: str = HEADER) -> Path:
    f = tmp_path / "t.csv"
    f.write_text(header + body)
    return f


def test_template_loads() -> None:
    trades = load_trades_csv(ROOT / "examples" / "template.csv")
    assert len(trades) == 3
    assert trades[1].price == Decimal("0.4")  # from decimal_odds 2.50
    assert trades[2].won is None and not trades[2].settled
    assert trades[0].pnl == Decimal("150")  # 100/0.4 - 100
    assert trades[1].pnl == Decimal("-100")


def test_error_names_line_and_column(tmp_path: Path) -> None:
    f = write(
        tmp_path,
        "a,2026-01-01T00:00:00Z,,M,S,100,0.4,,0,true,live\n"
        "b,2026-01-01T00:00:00Z,,M,S,100,1.2,,0,true,live\n"
        "c,not-a-date,,M,S,-5,0.4,,0,maybe,live\n",
    )
    with pytest.raises(TradeFileError) as ei:
        load_trades_csv(f)
    msgs = [str(e) for e in ei.value.errors]
    assert any(m.startswith("line 3, column 'price'") for m in msgs)
    assert any(m.startswith("line 4, column 'won'") for m in msgs)
    # line 4's won error short-circuits; fix it and the others surface
    f = write(tmp_path, "c,not-a-date,,M,S,-5,0.4,,0,true,live\n")
    with pytest.raises(TradeFileError) as ei:
        load_trades_csv(f)
    msgs = [str(e) for e in ei.value.errors]
    assert any(m.startswith("line 2, column 'placed_at'") for m in msgs)
    assert any(m.startswith("line 2, column 'stake'") for m in msgs)


def test_header_problems(tmp_path: Path) -> None:
    f = write(tmp_path, "a,M\n", header="trade_id,bogus\n")
    with pytest.raises(TradeFileError) as ei:
        load_trades_csv(f)
    text = str(ei.value)
    assert "unknown column(s) ['bogus']" in text
    assert "missing required column(s)" in text
    assert "need a 'price' or a 'decimal_odds' column" in text


def test_price_odds_disagree_and_duplicates(tmp_path: Path) -> None:
    f = write(
        tmp_path,
        "a,2026-01-01T00:00:00Z,,M,S,100,0.40,2.0,0,true,live\n"
        "b,2026-01-01T00:00:00Z,,M,S,100,0.40,,0,true,live\n"
        "b,2026-01-01T00:00:00Z,,M,S,100,0.40,,0,true,live\n",
    )
    with pytest.raises(TradeFileError) as ei:
        load_trades_csv(f)
    msgs = [str(e) for e in ei.value.errors]
    assert any("line 2" in m and "disagrees" in m for m in msgs)
    assert any(m.startswith("line 4, column 'trade_id': duplicate of line 3") for m in msgs)


def test_settled_before_placed(tmp_path: Path) -> None:
    f = write(tmp_path, "a,2026-01-02T00:00:00Z,2026-01-01T00:00:00Z,M,S,100,0.4,,0,true,live\n")
    with pytest.raises(TradeFileError, match="settled_at is earlier"):
        load_trades_csv(f)


def test_naive_timestamps_are_utc(tmp_path: Path) -> None:
    f = write(tmp_path, "a,2026-01-01 12:00:00,,M,S,100,0.4,,,W,backtest\n")
    (t,) = load_trades_csv(f)
    assert t.placed_at.utcoffset() is not None and t.placed_at.hour == 12
    assert t.won is True and t.segment == "backtest" and t.fee == 0


def test_extra_cells(tmp_path: Path) -> None:
    f = write(tmp_path, "a,2026-01-01T00:00:00Z,,M,S,100,0.4,,0,true,live,oops\n")
    with pytest.raises(TradeFileError, match="line 2: row has more cells than the header"):
        load_trades_csv(f)
