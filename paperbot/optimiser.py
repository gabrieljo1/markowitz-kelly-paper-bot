"""Markowitz mean-variance optimiser: maximise Sharpe ratio.

- Expected returns: mean of the rolling daily-return window, annualised.
- Covariance: Ledoit-Wolf shrinkage toward a scaled-identity target
  (Ledoit & Wolf 2004, "A well-conditioned estimator for
  large-dimensional covariance matrices"), annualised.
- Constraints: fully invested, long-only, per-asset weight cap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from paperbot.config import load_config


def ledoit_wolf_cov(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage covariance estimator.

    Shrinks the sample covariance toward mu*I where mu is the mean
    sample variance. Returns (shrunk covariance, shrinkage intensity).
    """
    X = np.asarray(returns, dtype=float)
    t, n = X.shape
    X = X - X.mean(axis=0)

    sample = X.T @ X / t  # sample covariance (MLE)
    mu = np.trace(sample) / n  # scaled-identity target level
    target = mu * np.eye(n)

    # d^2: distance between sample cov and target
    d2 = np.sum((sample - target) ** 2) / n

    # b^2: estimation error of the sample covariance
    b2_sum = 0.0
    for k in range(t):
        xk = X[k][:, None]
        b2_sum += np.sum((xk @ xk.T - sample) ** 2)
    b2 = min(b2_sum / (t**2 * n), d2)

    shrinkage = 0.0 if d2 == 0 else b2 / d2
    shrunk = shrinkage * target + (1.0 - shrinkage) * sample
    return shrunk, shrinkage


class PortfolioOptimiser:
    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        opt = self.config["optimiser"]
        self.window = opt["return_window"]
        self.max_weight = opt["max_weight"]
        self.min_weight = opt["min_weight"]
        self.rf = opt["risk_free_rate"]
        self.periods = opt["trading_days_per_year"]

    # ------------------------------------------------------------------
    def estimate(self, returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Annualised expected returns and Ledoit-Wolf covariance from the
        trailing `window` rows of daily returns."""
        if len(returns) < self.window:
            raise ValueError(f"Need at least {self.window} return rows, got {len(returns)}")
        window = returns.iloc[-self.window :].to_numpy()
        mu = window.mean(axis=0) * self.periods
        cov, _ = ledoit_wolf_cov(window)
        cov = cov * self.periods
        return mu, cov

    def sharpe(self, weights: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
        ret = weights @ mu
        vol = np.sqrt(weights @ cov @ weights)
        if vol <= 0:
            return 0.0
        return (ret - self.rf) / vol

    def optimise(self, returns: pd.DataFrame) -> dict:
        """Solve for max-Sharpe weights. Returns a dict with weights,
        expected return, volatility and Sharpe ratio (all annualised)."""
        mu, cov = self.estimate(returns)
        n = len(mu)

        # Feasibility: n assets at max_weight must be able to sum to 1.
        if n * self.max_weight < 1.0:
            raise ValueError(f"max_weight={self.max_weight} infeasible for {n} assets")

        x0 = np.full(n, 1.0 / n)
        bounds = [(self.min_weight, self.max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        result = minimize(
            lambda w: -self.sharpe(w, mu, cov),
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        if not result.success:
            # Fall back to equal weight rather than crash a live loop.
            weights = x0
        else:
            weights = np.clip(result.x, self.min_weight, self.max_weight)
            weights = weights / weights.sum()

        exp_ret = float(weights @ mu)
        vol = float(np.sqrt(weights @ cov @ weights))
        return {
            "weights": dict(zip(returns.columns, np.round(weights, 6), strict=True)),
            "expected_return": exp_ret,
            "volatility": vol,
            "sharpe": self.sharpe(weights, mu, cov),
            "converged": bool(result.success),
        }
