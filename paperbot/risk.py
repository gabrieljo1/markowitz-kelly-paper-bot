"""Risk management layer.

Two guards run before any paper rebalance is executed:
- Max drawdown guard: if the portfolio equity curve has fallen more than
  `max_drawdown` from its running peak, block new rebalances.
- Volatility threshold: if the proposed portfolio's annualised volatility
  (realised, over `vol_window` days) exceeds `max_volatility`, block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from paperbot.config import load_config


def max_drawdown(equity: pd.Series | np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of an equity curve, as a positive
    fraction (0.10 == -10% from peak). Returns 0.0 for empty/flat input."""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return 0.0
    peaks = np.maximum.accumulate(values)
    drawdowns = (peaks - values) / peaks
    return float(np.max(drawdowns))


def current_drawdown(equity: pd.Series | np.ndarray) -> float:
    """Drawdown of the latest equity point from the running peak."""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return 0.0
    peak = float(np.max(values))
    return float((peak - values[-1]) / peak)


def portfolio_volatility(
    weights: np.ndarray, returns: pd.DataFrame, window: int, periods_per_year: int = 252
) -> float:
    """Annualised realised volatility of the weighted portfolio over the
    trailing `window` rows of (daily) returns."""
    tail = returns.iloc[-window:]
    port_rets = tail.to_numpy() @ np.asarray(weights, dtype=float)
    if len(port_rets) < 2:
        return 0.0
    return float(np.std(port_rets, ddof=1) * np.sqrt(periods_per_year))


@dataclass
class RiskVerdict:
    allowed: bool
    reasons: list[str]

    def __bool__(self) -> bool:
        return self.allowed


class RiskManager:
    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        risk = self.config["risk"]
        self.max_dd = risk["max_drawdown"]
        self.max_vol = risk["max_volatility"]
        self.vol_window = risk["vol_window"]
        self.periods = self.config["optimiser"]["trading_days_per_year"]

    def check(
        self,
        equity_curve: pd.Series | np.ndarray | list,
        proposed_weights: np.ndarray | list,
        asset_returns: pd.DataFrame,
    ) -> RiskVerdict:
        """Evaluate all guards. Returns a verdict with failure reasons."""
        reasons = []

        dd = current_drawdown(equity_curve)
        if dd > self.max_dd:
            reasons.append(f"drawdown {dd:.2%} exceeds limit {self.max_dd:.2%}")

        vol = portfolio_volatility(
            np.asarray(proposed_weights, dtype=float),
            asset_returns,
            self.vol_window,
            self.periods,
        )
        if vol > self.max_vol:
            reasons.append(f"portfolio vol {vol:.2%} exceeds limit {self.max_vol:.2%}")

        return RiskVerdict(allowed=not reasons, reasons=reasons)
