# matplotlib ships only partial annotations; its "partially unknown" members are not ours.
# pyright: reportUnknownMemberType=false
"""Static charts (matplotlib, Agg backend) so reports render fully offline."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from edge_check.metrics import Analysis

# Reference palette, light mode (validated categorical slot 1 + neutral ink).
STRATEGY = "#257de0"
MARKET = "#8a8a8a"
LOSS_FILL = "#ec4647"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

ChartFn = Callable[[Analysis], Figure]


def _style(ax: Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_xlabel("Trade number (in order placed)", color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _fig() -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=110)
    fig.patch.set_facecolor("white")
    return fig, ax


def equity_chart(a: Analysis) -> Figure:
    fig, ax = _fig()
    eq = np.asarray(a.drawdown.equity)
    x = np.arange(1, eq.size + 1)
    peak = np.maximum.accumulate(np.maximum(eq, 0.0))
    ax.fill_between(x, eq, peak, where=peak > eq, color=LOSS_FILL, alpha=0.15, linewidth=0)
    ax.axhline(0, color=MARKET, linewidth=1)
    ax.plot(x, eq, color=STRATEGY, linewidth=2)
    if a.drawdown.peak_index is not None:
        i = a.drawdown.peak_index
        ax.plot([i + 1], [eq[i]], "o", color=STRATEGY, markersize=6, markeredgecolor="white")
        ax.annotate(
            f"peak {eq[i]:,.0f}",
            (i + 1, eq[i]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color=INK,
        )
    _style(ax, "Cumulative profit (shaded: distance below the previous peak)", "Profit")
    fig.tight_layout()
    return fig


def rolling_chart(a: Analysis) -> Figure:
    fig, ax = _fig()
    r = np.asarray(a.rolling_edge) * 100
    x = np.arange(a.rolling_k, a.rolling_k + r.size)
    ax.axhline(0, color=MARKET, linewidth=1)
    ax.annotate(
        "market (no edge)",
        (x[0] if r.size else 0, 0),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=8,
        color=INK_2,
    )
    ax.plot(x, r, color=STRATEGY, linewidth=2)
    _style(ax, f"Edge over the last {a.rolling_k} trades", "Edge (pp)")
    fig.tight_layout()
    return fig


def wins_chart(a: Analysis) -> Figure:
    fig, ax = _fig()
    x = np.arange(1, len(a.cum_actual_wins) + 1)
    ax.plot(
        x,
        a.cum_expected_wins,
        color=MARKET,
        linewidth=2,
        linestyle="--",
        label="Expected wins (market prices)",
    )
    ax.plot(x, a.cum_actual_wins, color=STRATEGY, linewidth=2, label="Actual wins")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    _style(ax, "Actual vs expected wins", "Wins")
    fig.tight_layout()
    return fig


CHARTS: dict[str, tuple[str, ChartFn]] = {
    "equity": ("Cumulative profit with drawdowns shaded", equity_chart),
    "rolling": ("Rolling edge", rolling_chart),
    "wins": ("Actual vs expected wins", wins_chart),
}


def to_svg(fig: Figure) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg") :]


def render_svgs(a: Analysis) -> dict[str, str]:
    return {k: to_svg(fn(a)) for k, (_, fn) in CHARTS.items()}


def save_pngs(a: Analysis, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for k, (_, fn) in CHARTS.items():
        fig = fn(a)
        path = directory / f"{k}.png"
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
        out[k] = path
    return out
