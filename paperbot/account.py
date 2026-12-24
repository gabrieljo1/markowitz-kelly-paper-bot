"""Paper-trading execution layer. No broker, no real money.

Maintains a virtual account (cash + share positions), converts target
weights into share deltas at current prices, and appends every fill to
a JSON trade log.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from paperbot.config import load_config


class PaperAccount:
    """Virtual long-only account: cash plus fractional share positions."""

    def __init__(self, config: dict | None = None, log_path: Path | str | None = None):
        self.config = config or load_config()
        exec_cfg = self.config["execution"]
        self.cash = float(exec_cfg["initial_capital"])
        self.positions: dict[str, float] = {}  # ticker -> shares
        self.log_path = Path(log_path or Path(__file__).parent / exec_cfg["trade_log"])

    # ------------------------------------------------------------------
    def save_state(self, path: Path | str) -> None:
        """Persist cash and positions so a restart resumes the same account."""
        state = {
            "cash": self.cash,
            "positions": self.positions,
            "saved_at": datetime.now(UTC).isoformat(),
        }
        Path(path).write_text(json.dumps(state, indent=2))

    def load_state(self, path: Path | str) -> bool:
        """Restore a previously saved account state. Returns True if loaded."""
        path = Path(path)
        if not path.exists():
            return False
        try:
            state = json.loads(path.read_text())
            self.cash = float(state["cash"])
            self.positions = {t: float(s) for t, s in state["positions"].items()}
            return True
        except (json.JSONDecodeError, KeyError, ValueError):
            return False

    # ------------------------------------------------------------------
    def portfolio_value(self, prices: dict[str, float]) -> float:
        value = self.cash
        for ticker, shares in self.positions.items():
            value += shares * prices[ticker]
        return value

    def current_weights(self, prices: dict[str, float]) -> dict[str, float]:
        total = self.portfolio_value(prices)
        return {t: (self.positions.get(t, 0.0) * prices[t]) / total for t in prices}

    # ------------------------------------------------------------------
    def rebalance(
        self,
        target_weights: dict[str, float],
        prices: dict[str, float],
        timestamp: str | None = None,
        note: str = "",
    ) -> list[dict]:
        """Trade the account to the target weights at the given prices.

        Returns the list of paper fills (also appended to the JSON log).
        """
        timestamp = timestamp or datetime.now(UTC).isoformat()
        total = self.portfolio_value(prices)
        fills = []

        for ticker, weight in target_weights.items():
            price = prices[ticker]
            target_shares = (weight * total) / price
            delta = target_shares - self.positions.get(ticker, 0.0)
            if abs(delta * price) < 0.01:  # ignore sub-cent dust
                continue
            self.positions[ticker] = target_shares
            self.cash -= delta * price
            fills.append(
                {
                    "timestamp": timestamp,
                    "ticker": ticker,
                    "side": "BUY" if delta > 0 else "SELL",
                    "shares": round(abs(delta), 6),
                    "price": round(price, 4),
                    "notional": round(abs(delta) * price, 2),
                    "mode": "paper",
                    "note": note,
                }
            )

        if fills:
            self._append_log(fills, total, target_weights, timestamp)
        return fills

    # ------------------------------------------------------------------
    def _append_log(
        self,
        fills: list[dict],
        portfolio_value: float,
        target_weights: dict[str, float],
        timestamp: str,
    ) -> None:
        entry = {
            "timestamp": timestamp,
            "portfolio_value": round(portfolio_value, 2),
            "cash_after": round(self.cash, 2),
            "target_weights": {t: round(w, 4) for t, w in target_weights.items()},
            "fills": fills,
        }
        log = []
        if self.log_path.exists():
            try:
                log = json.loads(self.log_path.read_text())
            except json.JSONDecodeError:
                log = []
        log.append(entry)
        self.log_path.write_text(json.dumps(log, indent=2))
