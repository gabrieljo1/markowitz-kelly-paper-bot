"""The README chart: growth of $1 for each strategy, over both backtest periods."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"equal": "Equal weight", "baseline": "Markowitz", "kelly": "Markowitz + Kelly"}
COLOURS = {"equal": "#257de0", "baseline": "#f47230", "kelly": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e2e2e0"
TITLES = {"daily": "Daily rebalancing", "hourly": "Hourly rebalancing, as the bot runs"}


def _panel(ax, period: str, curves: dict[str, pd.Series]) -> None:
    ends = []
    for name, equity in ((n, e) for n, e in curves.items() if n in LABELS):
        growth = equity.groupby(equity.index.normalize()).last() / equity.iloc[0]
        ax.plot(growth.index, growth, color=COLOURS[name], linewidth=1.6, label=LABELS[name])
        ends.append(f"{LABELS[name]} {growth.iloc[-1]:.2f}")
    first, last = growth.index[0], growth.index[-1]
    ax.set_title(
        f"{TITLES[period]}, {first.year} to {last.year}", loc="left", fontsize=11, color=INK
    )
    if period == "daily":
        ax.set_yscale("log")
        ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        ax.set_yticks(ticks, [f"${t:g}" for t in ticks])
        ax.minorticks_off()
    else:
        ax.yaxis.set_major_formatter("${x:.2f}")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_xlabel("Ends at: " + ", ".join(ends), fontsize=9, color=MUTED, loc="left")


def save_chart(curves: dict[str, dict[str, pd.Series]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, period in zip(axes, ("daily", "hourly"), strict=True):
        _panel(ax, period, curves[period])
    fig.suptitle("Growth of $1 after trading costs", x=0.01, ha="left", fontsize=13, color=INK)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=3, frameon=False, fontsize=10)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
