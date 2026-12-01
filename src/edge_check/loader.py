"""CSV loading with validation errors that name the offending line and column."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from edge_check.models import Trade

COLUMNS: tuple[str, ...] = tuple(Trade.model_fields)
REQUIRED: frozenset[str] = frozenset({"trade_id", "placed_at", "market", "side", "stake"})

EXTRA = "__extra_cells__"

_TRUE = {"true", "1", "yes", "y", "w", "win", "won"}
_FALSE = {"false", "0", "no", "n", "l", "loss", "lost"}


@dataclass(frozen=True)
class RowError:
    line: int  # 1-based line number in the file (header is line 1)
    column: str | None
    message: str
    value: str | None = None

    def __str__(self) -> str:
        where = f"line {self.line}" + (f", column '{self.column}'" if self.column else "")
        got = f" (got {self.value!r})" if self.value is not None else ""
        return f"{where}: {self.message}{got}"


class TradeFileError(ValueError):
    def __init__(self, path: str, errors: list[RowError]) -> None:
        self.path = path
        self.errors = errors
        shown = "\n".join(f"  - {e}" for e in errors[:50])
        more = f"\n  ... and {len(errors) - 50} more" if len(errors) > 50 else ""
        super().__init__(f"{path}: {len(errors)} problem(s)\n{shown}{more}")


def _parse_won(raw: str) -> bool | str | None:
    v = raw.strip().lower()
    if v == "":
        return None
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    return raw  # invalid: returned as-is so the caller can report it


def _clean(row: dict[str, str]) -> tuple[dict[str, object], list[tuple[str, str, str]]]:
    out: dict[str, object] = {}
    bad: list[tuple[str, str, str]] = []
    for key, raw in row.items():
        v = (raw or "").strip()
        if key == "won":
            parsed = _parse_won(v)
            if isinstance(parsed, str):
                bad.append((key, "expected true/false (also accepts W/L, 1/0, yes/no)", v))
            else:
                out[key] = parsed
        elif v == "":
            continue  # empty cell -> field default
        else:
            out[key] = v
    return out, bad


def parse_rows(rows: Iterable[dict[str, str]], header: list[str], source: str) -> list[Trade]:
    errors: list[RowError] = []
    unknown = [c for c in header if c not in COLUMNS]
    if unknown:
        errors.append(
            RowError(1, None, f"unknown column(s) {unknown}; expected a subset of {list(COLUMNS)}")
        )
    missing = sorted(REQUIRED - set(header))
    if missing:
        errors.append(RowError(1, None, f"missing required column(s) {missing}"))
    if "price" not in header and "decimal_odds" not in header:
        errors.append(RowError(1, None, "need a 'price' or a 'decimal_odds' column"))
    if errors:
        raise TradeFileError(source, errors)

    trades: list[Trade] = []
    seen: dict[str, int] = {}
    for i, row in enumerate(rows):
        line = i + 2
        if EXTRA in row:  # extra cells beyond the header
            errors.append(RowError(line, None, "row has more cells than the header"))
            continue
        data, bad = _clean(row)
        for col, msg, val in bad:
            errors.append(RowError(line, col, msg, val))
        if bad:
            continue
        if "price" not in data and "decimal_odds" not in data:
            errors.append(RowError(line, "price", "either price or decimal_odds is required"))
            continue
        try:
            t = Trade.model_validate(data)
        except ValidationError as exc:
            for err in exc.errors():
                loc = err.get("loc", ())
                col = str(loc[0]) if loc else None
                val = row.get(col) if col else None
                errors.append(RowError(line, col, err["msg"], val))
            continue
        if t.trade_id in seen:
            errors.append(
                RowError(line, "trade_id", f"duplicate of line {seen[t.trade_id]}", t.trade_id)
            )
            continue
        seen[t.trade_id] = line
        trades.append(t)
    if errors:
        raise TradeFileError(source, errors)
    return trades


def load_trades_csv(path: str | Path) -> list[Trade]:
    p = Path(path)
    with p.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, restkey=EXTRA)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        return parse_rows(reader, header, str(p))


def write_trades_csv(trades: Iterable[Trade], path: str | Path) -> None:
    """Write trades in the same 1:1 column format ``load_trades_csv`` reads."""
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), lineterminator="\n")
        w.writeheader()
        for t in trades:
            row = t.model_dump(mode="json")
            w.writerow({k: "" if row[k] is None else row[k] for k in COLUMNS})
