"""A virtual long-only account: cash plus fractional shares. No broker, no real money."""

from __future__ import annotations

_DUST = 0.01  # ignore trades worth less than a cent


class PaperAccount:
    def __init__(self, cash: float, cost_bps: float = 0.0):
        self.cash = float(cash)
        self.positions: dict[str, float] = {}  # ticker -> shares
        self.costs = 0.0  # total paid so far
        self.traded = 0.0  # total value traded so far
        self._rate = cost_bps / 10_000

    def value(self, prices: dict[str, float]) -> float:
        return self.cash + sum(n * prices[t] for t, n in self.positions.items())

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        total = self.value(prices)
        return {t: self.positions.get(t, 0.0) * p / total for t, p in prices.items()}

    def rebalance(self, target: dict[str, float], prices: dict[str, float]) -> list[dict]:
        """Trade to the target weights at these prices and return the fills.

        Anything held but not in ``target`` is sold. The cost is set aside before sizing, so a
        fully invested target cannot overdraw the account.
        """
        total = self.value(prices)
        wanted = {t: target.get(t, 0.0) for t in {**self.positions, **target}}
        moves = (abs(w * total - self.positions.get(t, 0.0) * prices[t]) for t, w in wanted.items())
        total -= self._rate * sum(m for m in moves if m >= _DUST)

        fills = []
        for ticker, weight in wanted.items():
            price = prices[ticker]
            shares = weight * total / price
            delta = shares - self.positions.get(ticker, 0.0)
            notional = abs(delta) * price
            if notional < _DUST:
                continue
            cost = notional * self._rate
            self.cash -= delta * price + cost
            self.costs += cost
            self.traded += notional
            if shares > 0:
                self.positions[ticker] = shares
            else:
                self.positions.pop(ticker, None)
            side = "BUY" if delta > 0 else "SELL"
            fills.append({"ticker": ticker, "side": side, "shares": abs(delta), "price": price})
        return fills

    def to_dict(self) -> dict:
        return {
            "cash": self.cash,
            "positions": self.positions,
            "costs": self.costs,
            "traded": self.traded,
        }

    @classmethod
    def from_dict(cls, state: dict, cost_bps: float = 0.0) -> PaperAccount:
        account = cls(state["cash"], cost_bps)
        account.positions = dict(state["positions"])
        account.costs = state["costs"]
        account.traded = state["traded"]
        return account
