from __future__ import annotations

import importlib.util
from pathlib import Path

from edge_check.grade import grade
from edge_check.loader import load_trades_csv, write_trades_csv
from edge_check.metrics import Config, analyze

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_motivating_case_is_reproducible_and_has_the_documented_shape(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("mk", EXAMPLES / "make_motivating_case.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "m.csv"
    write_trades_csv(mod.main(), out)
    assert out.read_text() == (EXAMPLES / "motivating_case.csv").read_text()

    trades = load_trades_csv(EXAMPLES / "motivating_case.csv")
    a = analyze(trades, Config(n_boot=500))
    assert (a.edge.n, a.edge.actual_wins) == (163, 70)  # 70-93 record
    assert all(2.3 <= float(t.decimal_odds or 0) <= 2.9 for t in trades)
    assert 0.06 < a.returns.roi < 0.08
    assert a.decay is not None and a.decay.decayed
    assert grade(a).letter == "F"
